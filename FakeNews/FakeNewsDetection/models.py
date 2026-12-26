from datetime import datetime, timezone

from flask_login import UserMixin

from FakeNewsDetection import db, loginManager


@loginManager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(20), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(60), nullable=False)
    news = db.relationship("News", backref="sender", lazy=True)

    def __repr__(self):
        return f"User('{self.username}', '{self.email}')"


class News(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(50), nullable=False)
    datePosted = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    content = db.Column(db.Text, nullable=False)
    result = db.Column(db.String(140), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)

    def __repr__(self):
        return f"News('{self.title}', '{self.result}', '{self.datePosted}')"
