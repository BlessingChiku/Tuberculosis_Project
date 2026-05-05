from app import app, db
from models import User

with app.app_context():
    # Create an Admin user
    admin = User(username='admin', password='adminpassword', role='Admin')
    
    # Create a Radiologist user for testing the AI
    radiologist = User(username='blessing', password='password123', role='Radiologist')
    
    db.session.add(admin)
    db.session.add(radiologist)
    db.session.commit()
    
    print("Default users created successfully!")
