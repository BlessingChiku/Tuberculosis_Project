import os
import torch
import torch.nn as nn
import cv2
import pandas as pd
import numpy as np
from datetime import datetime
from functools import wraps
from io import BytesIO
from flask import Flask, render_template, request, redirect, url_for, flash, abort, send_file
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.utils import secure_filename
from torchvision import transforms, models
from PIL import Image

from models import db, User, DiagnosticHistory

basedir = os.path.abspath(os.path.dirname(__file__))
app = Flask(__name__)
app.config['SECRET_KEY'] = 'TB_Insight_Secure_Key_2026'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'instance', 'project.db')
app.config['UPLOAD_FOLDER'] = os.path.join(basedir, 'static', 'uploads')

db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

def role_required(*roles):
    def wrapper(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if not current_user.is_authenticated or current_user.role not in roles:
                flash(f"Access Denied: Requires {', '.join(roles)} role.")
                return abort(403)
            return f(*args, **kwargs)
        return decorated_function
    return wrapper

def load_tb_model():
    model_arch = models.densenet121(weights=None)
    num_ftrs = model_arch.classifier.in_features
    model_arch.classifier = nn.Linear(num_ftrs, 2)
    try:
        checkpoint = torch.load('best_model.pth', map_location=torch.device('cpu'), weights_only=False)
        model_arch.load_state_dict(checkpoint, strict=False) if isinstance(checkpoint, dict) else model_arch.load_state_dict(checkpoint.state_dict())
    except: pass
    return model_arch

model = load_tb_model()
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = User.query.filter_by(username=request.form['username']).first()
        if user and user.password == request.form['password']:
            login_user(user)
            return redirect(url_for('staff_management') if user.role == 'Admin' else url_for('dashboard'))
        flash('Invalid credentials')
    return render_template('login.html')

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@app.route('/predict', methods=['POST'])
@login_required
@role_required('Radiologist', 'Doctor')
def predict():
    file = request.files.get('file')
    if file and file.filename != '':
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        img = Image.open(filepath).convert('RGB')
        img_t = transform(img).unsqueeze(0)

        features_blobs = []
        def hook_feature(module, input, output): features_blobs.append(output)
        handle = model.features.register_forward_hook(hook_feature)
        logits = model(img_t)
        handle.remove()

        probs = torch.nn.functional.softmax(logits, dim=1)
        confidence, predicted = torch.max(probs, 1)
        result = "TUBERCULOSIS" if predicted.item() == 1 else "NORMAL"

        model.zero_grad()
        score = logits[0, predicted.item()]
        grads = torch.autograd.grad(score, features_blobs[0], retain_graph=False)[0].detach()
        features = features_blobs[0].detach()
        weights = torch.mean(grads, dim=(2, 3), keepdim=True)
        cam = np.maximum(torch.sum(weights * features, dim=1).squeeze().numpy(), 0)
        if np.max(cam) != 0: cam = cam / np.max(cam)

        original_cv = cv2.imread(filepath)
        cam = cv2.GaussianBlur(cv2.resize(cam, (original_cv.shape[1], original_cv.shape[0])), (55, 55), 0)
        heatmap_filename = "map_" + filename
        heatmap_color = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        cv2.imwrite(os.path.join(app.config['UPLOAD_FOLDER'], heatmap_filename), cv2.addWeighted(original_cv, 0.5, heatmap_color, 0.5, 0))

        return render_template('dashboard.html', result=result, confidence=round(confidence.item()*100, 2),
                               image=filename, heatmap=heatmap_filename,
                               patient_name=request.form.get('patient_name'), patient_id=request.form.get('patient_id'))
    return redirect(url_for('dashboard'))

@app.route('/save_report', methods=['POST'])
@login_required
@role_required('Radiologist', 'Doctor')
def save_report():
    new_record = DiagnosticHistory(
        patient_name=request.form.get('patient_name'),
        patient_id=request.form.get('patient_id'),
        diagnosis=request.form.get('diagnosis'),
        confidence=float(request.form.get('confidence')),
        image_path=request.form.get('image_path'),
        heatmap_path=request.form.get('heatmap_path'),
        user_id=current_user.id
    )
    db.session.add(new_record)
    db.session.commit()
    flash("Report saved successfully!")
    return redirect(url_for('history'))

@app.route('/history')
@login_required
@role_required('Radiologist', 'Doctor', 'Nurse')
def history():
    records = DiagnosticHistory.query.order_by(DiagnosticHistory.date_created.desc()).all()
    return render_template('history.html', records=records)

@app.route('/export_excel')
@login_required
@role_required('Radiologist', 'Doctor', 'Admin')
def export_excel():
    records = DiagnosticHistory.query.all()
    data = [{'Date': r.date_created, 'ID': r.patient_id, 'Name': r.patient_name, 'Result': r.diagnosis} for r in records]
    df = pd.DataFrame(data)
    output = BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False)
    output.seek(0)
    return send_file(output, download_name="TB_Records.xlsx", as_attachment=True)

@app.route('/staff', methods=['GET', 'POST'])
@login_required
@role_required('Admin')
def staff_management():
    if request.method == 'POST':
        new_user = User(username=request.form.get('username'), password=request.form.get('password'), role=request.form.get('role'))
        db.session.add(new_user)
        db.session.commit()
    users = User.query.all()
    return render_template('staff.html', users=users)

@app.route('/delete_user/<int:user_id>')
@login_required
@role_required('Admin')
def delete_user(user_id):
    user = User.query.get_or_404(user_id)
    if user.id != current_user.id:
        db.session.delete(user)
        db.session.commit()
        flash("User deleted.")
    return redirect(url_for('staff_management'))

@app.route('/reset_password/<int:user_id>', methods=['POST'])
@login_required
@role_required('Admin')
def reset_password(user_id):
    user = User.query.get_or_404(user_id)
    user.password = request.form.get('new_password')
    db.session.commit()
    flash(f"Password reset for {user.username}")
    return redirect(url_for('staff_management'))

@app.route('/logout')
def logout():
    logout_user()
    return redirect(url_for('login'))

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)
