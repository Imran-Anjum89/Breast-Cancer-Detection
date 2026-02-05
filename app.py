import pickle
import os
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()
from flask import Flask, render_template, request, redirect, url_for, flash
from pymongo import MongoClient
from werkzeug.security import generate_password_hash, check_password_hash
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user

# --- App and Database Configuration ---
app = Flask(__name__)
# Require SECRET_KEY from environment for security
secret_key = os.environ.get('SECRET_KEY')
if not secret_key:
    raise RuntimeError('SECRET_KEY environment variable is not set. Set SECRET_KEY before starting the app.')
app.config['SECRET_KEY'] = secret_key

# --- MongoDB Atlas Connection ---
# Require MongoDB URI from environment to avoid committing credentials
MONGO_URI = os.environ.get('MONGO_URI')
if not MONGO_URI:
    raise RuntimeError('MONGO_URI environment variable is not set. Set MONGO_URI before starting the app.')
client = MongoClient(MONGO_URI)
db = client['cancer_prediction_app']
users_collection = db['users']
predictions_collection = db['predictions']

# --- Flask-Login Setup ---
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# --- User Model ---
class User(UserMixin):
    def __init__(self, username, password_hash, id):
        self.id = username
        self.password = password_hash
    @staticmethod
    def get(user_id):
        user_data = users_collection.find_one({'username': user_id})
        if user_data:
            return User(username=user_data['username'], password_hash=user_data['password'], id=user_data['username'])
        return None

@login_manager.user_loader
def load_user(user_id):
    return User.get(user_id)

# --- Load ALL THREE required components ---
model = pickle.load(open('random_forest_model.pkl', 'rb'))
label_encoder = pickle.load(open('label_encoder.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb')) # Load the scaler

# --- Routes ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user_data = users_collection.find_one({'username': username})
        if user_data and check_password_hash(user_data['password'], password):
            user = User.get(username)
            login_user(user)
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if users_collection.find_one({'username': username}):
            flash('Username already exists')
            return redirect(url_for('signup'))
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
        users_collection.insert_one({'username': username, 'password': hashed_password})
        
        # Automatically log in the new user
        user = User.get(username)
        login_user(user)
        return redirect(url_for('home'))
    return render_template('signup.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/')
@login_required
def home():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    # --- Step 1: Receive all 8 data points from the form ---
    raw_data = [
        float(request.form['mean-radius']),
        float(request.form['mean-texture']),
        float(request.form['mean-perimeter']),
        float(request.form['mean-area']),
        float(request.form['worst-radius']),
        float(request.form['worst-texture']),
        float(request.form['worst-perimeter']),
        float(request.form['worst-area'])
    ]

    # --- Step 2: Create a numpy array and SCALE the data ---
    arr = np.array([raw_data])
    arr_scaled = scaler.transform(arr) # Use the loaded scaler
    
    # --- Step 3: Predict using the scaled data ---
    pred = model.predict(arr_scaled)
    
    # --- Step 4: Decode the prediction ---
    decoded_prediction_code = label_encoder.inverse_transform(pred)[0]
    prediction_text = "Benign" if decoded_prediction_code == 1 else "Malignant"

    # --- Step 5: Save the original (unscaled) data to MongoDB ---
    predictions_collection.insert_one({
        'user_id': current_user.id,
        'mean_radius': raw_data[0],
        'mean_texture': raw_data[1],
        'mean_perimeter': raw_data[2],
        'mean_area': raw_data[3],
        'worst_radius': raw_data[4],
        'worst_texture': raw_data[5],
        'worst_perimeter': raw_data[6],
        'worst_area': raw_data[7],
        'prediction': prediction_text,
        'timestamp': datetime.utcnow()
    })
    
    return render_template('after.html', data=prediction_text)

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    if request.method == 'POST':
        new_username = request.form.get('new_username')
        
        # 1. Validation: Check if new username exists
        if users_collection.find_one({'username': new_username}):
            flash('Username already taken', 'error')
            return redirect(url_for('profile'))
        
        # 2. Update Users Collection
        old_username = current_user.id
        users_collection.update_one({'username': old_username}, {'$set': {'username': new_username}})
        
        # 3. Update Predictions Collection (Foreign Key)
        predictions_collection.update_many({'user_id': old_username}, {'$set': {'user_id': new_username}})
        
        # 4. Re-login with new ID to update session
        user = User.get(new_username)
        login_user(user)
        
        flash('Username updated successfully!', 'success')
        return redirect(url_for('profile'))
        
    # GET: Show profile + history
    user_predictions = list(predictions_collection.find({'user_id': current_user.id}))
    return render_template('profile.html', predictions=user_predictions)

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    app.run(debug=True)

# For Vercel deployment
app = app

