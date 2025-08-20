import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from flask import Flask, render_template, request, redirect, url_for, session
from g4f.client import Client
import warnings

warnings.filterwarnings('ignore')
app = Flask(__name__)
app.secret_key = 'your-secret-key-123'  # Change for production


import sqlite3
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()

    # Create the users table (if not already created)
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            dob DATE NOT NULL
        )
    ''')

    # Create a predictions table to store the prediction results
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            disease TEXT,
            risk_score REAL,
            interpretation TEXT,
            input_data TEXT,
            tablet_suggestions TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    ''')

    conn.commit()
    conn.close()

init_db()



# Configuration
DISEASES = ['diabetes', 'heart_stroke', 'lung_cancer', 'obesity', 'hiv']
NUMERIC_FEATURES = ['age', 'bmi', 'glucose', 'blood_pressure']
CATEGORICAL_FEATURES = ['cholesterol']

# Initialize GPT-4o-mini client
client = Client()

class DiseasePredictor:
    def __init__(self):
        self.models = {}
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', Pipeline([
                    ('scaler', StandardScaler())
                ]), NUMERIC_FEATURES),
                ('cat', Pipeline([
                    ('onehot', OneHotEncoder(handle_unknown='ignore'))
                ]), CATEGORICAL_FEATURES)
            ])

        # Pre-train models
        for disease in DISEASES:
            self._train_model(disease)

    def _generate_data(self, disease):
        """Generate synthetic training data"""
        data = pd.DataFrame({
            'age': np.random.randint(20, 80, 100),
            'bmi': np.random.uniform(18, 40, 100),
            'glucose': np.random.randint(70, 200, 100),
            'blood_pressure': np.random.randint(90, 180, 100),
            'cholesterol': np.random.choice(['normal', 'high'], 100),
            'has_disease': np.random.choice([0, 1], 100)
        })
        return data

    def _train_model(self, disease):
        """Train and store a model for specific disease"""
        data = self._generate_data(disease)
        X = data.drop('has_disease', axis=1)
        y = data['has_disease']

        model = Pipeline([
            ('preprocessor', self.preprocessor),
            ('classifier', RandomForestClassifier(n_estimators=100))
        ])

        model.fit(X, y)
        self.models[disease] = model

    def predict(self, disease, input_data):
        """Make prediction for given input"""
        input_df = pd.DataFrame([input_data])
        return self.models[disease].predict_proba(input_df)[0][1]

predictor = DiseasePredictor()

def get_tablet_suggestions(disease, risk_score, input_data):
    """Get tablet suggestions from GPT-4o-mini model"""
    prompt = (f"Based on the following information, suggest tablets for {disease} risk management:\n"
              f"Risk Score: {risk_score}%\n"
              f"Input Data: {input_data}\n")

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        web_search=False
    )
    return response.choices[0].message.content

@app.route('/index')
def home():
    return render_template('index.html', diseases=DISEASES)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get and validate form data
        input_data = {
            'age': int(request.form['age']),
            'bmi': float(request.form['bmi']),
            'glucose': int(request.form['glucose']),
            'blood_pressure': int(request.form['blood_pressure']),
            'cholesterol': request.form['cholesterol']
        }

        disease = request.form['disease']
        risk_score = predictor.predict(disease, input_data) * 100

        # Get tablet suggestions
        tablet_suggestions = get_tablet_suggestions(disease, risk_score, input_data)

        # Get user ID from session
        user_id = session.get('user_id')

        # Store prediction result in the database
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute('''
            INSERT INTO predictions (user_id, disease, risk_score, interpretation, input_data, tablet_suggestions)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (user_id, disease, round(risk_score, 2), get_interpretation(risk_score), str(input_data), tablet_suggestions))
        conn.commit()
        conn.close()

        # Store results in the session for the results page
        session['results'] = {
            'disease': disease,
            'risk_score': round(risk_score, 2),
            'interpretation': get_interpretation(risk_score),
            'input_data': input_data,
            'tablet_suggestions': tablet_suggestions
        }

        return redirect(url_for('results'))

    except Exception as e:
        return render_template('index.html',
                            error=str(e),
                            diseases=DISEASES,
                            form_data=request.form)


@app.route('/results')
def results():
    if 'results' not in session:
        return redirect(url_for('home'))
    return render_template('results.html', **session['results'])

def get_interpretation(score):
    if score >= 70: return "High risk - Consult a doctor immediately"
    elif score >= 40: return "Moderate risk - Consider lifestyle changes"
    return "Low risk - Maintain healthy habits"


from werkzeug.security import generate_password_hash, check_password_hash
from flask import Flask, render_template, request, redirect, url_for, session

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        age = int(request.form['age'])
        email = request.form['email']
        password = request.form['password']
        dob = request.form['dob']

        # Hash the password
        hashed_password = generate_password_hash(password)

        # Save user data into the database
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute('''
            INSERT INTO users (name, age, email, password, dob)
            VALUES (?, ?, ?, ?, ?)
        ''', (name, age, email, hashed_password, dob))
        conn.commit()
        conn.close()

        return redirect(url_for('login'))

    return render_template('register.html')

@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        # Check the credentials in the database
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute('SELECT * FROM users WHERE email = ?', (email,))
        user = c.fetchone()
        conn.close()

        if user and check_password_hash(user[4], password):  # user[4] is the hashed password
            session['user_id'] = user[0]  # Store user ID in session
            session['user_email'] = user[3]  # Store user email in session
            return redirect(url_for('home'))

        return "Invalid email or password"

    return render_template('login.html')

import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

def send_email(to_email, subject, body):
    # Set up the server (Gmail example)
    sender_email = "daminmain@gmail.com"
    sender_password = "kpqtxqskedcykwjz"  # Use an app password if 2FA is enabled
    server = smtplib.SMTP('smtp.gmail.com', 587)
    server.starttls()
    server.login(sender_email, sender_password)

    # Create the email
    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = to_email
    msg['Subject'] = subject

    # Attach the body to the email
    msg.attach(MIMEText(body, 'plain'))

    # Send the email
    server.sendmail(sender_email, to_email, msg.as_string())

    # Close the server
    server.quit()


import sqlite3

def get_users_and_predictions():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()

    # Fetch users and their predictions
    c.execute('''
        SELECT u.name, u.email, p.disease, p.tablet_suggestions
        FROM users u
        JOIN predictions p ON u.id = p.user_id
    ''')
    users = c.fetchall()
    conn.close()

    return users

@app.route('/profile')
def profile():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    user_id = session['user_id']

    # Retrieve user details from the database
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('SELECT * FROM users WHERE id = ?', (user_id,))
    user = c.fetchone()
    conn.close()

    return render_template('profile.html', user=user)


from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from datetime import datetime

def send_reminder_emails():
    users = get_users_and_predictions()
    
    # Compose and send emails to each user
    for user in users:
        name, email, disease, tablet_suggestions = user
        subject = f"Reminder: Your Disease Risk Details - {disease.capitalize()}"
        body = f"""
        Hello {name},

        This is a reminder regarding your recent health prediction.

        Disease: {disease.capitalize()}
        Tablet Suggestions: {tablet_suggestions}

        Please take necessary actions accordingly.

        Best regards,
        Health Prediction Team
        """
        send_email(email, subject, body)
        print(f"Reminder email sent to {email} at {datetime.now()}.")

# Schedule the task
scheduler = BackgroundScheduler()

# Schedule at 9:00 AM every day
scheduler.add_job(send_reminder_emails, CronTrigger(hour=9, minute=0))

# Schedule at 8:30 PM every day
scheduler.add_job(send_reminder_emails, CronTrigger(hour=13, minute=58))

# Start the scheduler
scheduler.start()

if __name__ == '__main__':
    app.run(debug=True)
