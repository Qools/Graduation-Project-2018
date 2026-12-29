from flask import flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user

from FakeNewsDetection import app, bcrypt, db
from FakeNewsDetection.Classifiers.model_store import (
    get_model_metrics,
    predict_news_with_proba,
)
from FakeNewsDetection.forms import (
    CheckForm,
    LoginForm,
    RegistrationForm,
    UpdateAccountForm,
)
from FakeNewsDetection.models import News, User


@app.route("/")
@app.route("/home")
def home():
    metrics = get_model_metrics()
    return render_template("home.html", title="Home", metrics=metrics)


@app.route("/index")
@login_required
def index():
    news = News.query.order_by(News.datePosted.desc()).all()
    return render_template("Index.html", title="Results", news=news)


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("index"))
    form = RegistrationForm()
    if form.validate_on_submit():
        hash_pw = bcrypt.generate_password_hash(form.password.data).decode("utf-8")
        user = User(
            username=form.username.data, email=form.email.data, password=hash_pw
        )
        db.session.add(user)
        db.session.commit()
        flash("Account has been created. You can log in", "success")
        return redirect(url_for("login"))
    return render_template("register.html", title="Register", form=form)


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("index"))
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data).first()
        if user and bcrypt.check_password_hash(user.password, form.password.data):
            login_user(user, remember=form.remember.data)
            next_page = request.args.get("next")
            return redirect(next_page) if next_page else redirect(url_for("index"))
        flash("Login Unsuccessful. Please check email and password", "danger")
    return render_template("login.html", title="Login", form=form)


@app.route("/logout")
def logout():
    logout_user()
    return redirect(url_for("home"))


@app.route("/account", methods=["GET", "POST"])
@login_required
def account():
    form = UpdateAccountForm()
    if form.validate_on_submit():
        current_user.username = form.username.data
        current_user.email = form.email.data
        db.session.commit()
        flash("Your account has been updated!", "success")
        return redirect(url_for("account"))
    elif request.method == "GET":
        form.username.data = current_user.username
        form.email.data = current_user.email
    return render_template("account.html", title="Account", form=form)


def _handle_prediction(form, model_name, title, endpoint):
    dt = [form.data.data]
    prediction, real_prob, fake_prob, matched = predict_news_with_proba(model_name, dt)
    confidence = (real_prob if prediction == 0 else fake_prob) * 100.0

    if matched < 3:
        verdict = "real" if prediction == 0 else "fake"
        result_text = (
            f"Low confidence — leaning {verdict} ({confidence:.1f}%). "
            "Very few known words matched; paste more text for better accuracy."
        )
        category = "warning"
    elif confidence < 60.0:
        verdict = "real" if prediction == 0 else "fake"
        result_text = (
            f"Uncertain — leaning {verdict} ({confidence:.1f}% confidence). "
            "Tip: paste a full paragraph or article for higher accuracy."
        )
        category = "warning"
    elif prediction == 0:
        result_text = f"The news is true ({confidence:.1f}% confidence)"
        category = "success"
    else:
        result_text = f"The news is fake ({confidence:.1f}% confidence)"
        category = "danger"

    news = News(
        content=form.data.data,
        result=result_text,
        title=title,
        sender=current_user,
    )
    db.session.add(news)
    db.session.commit()
    flash(result_text, category)
    return redirect(url_for(endpoint))


@app.route("/logisticRegression", methods=["GET", "POST"])
@login_required
def logRegression():
    form = CheckForm()
    if form.validate_on_submit():
        return _handle_prediction(
            form, "logistic_regression", "Logistic Regression", "logRegression"
        )
    return render_template("logReg.html", title="Logistic Regression", form=form)


@app.route("/randomForrest", methods=["GET", "POST"])
@login_required
def randomForest():
    form = CheckForm()
    if form.validate_on_submit():
        return _handle_prediction(
            form, "random_forest", "Random Forest", "randomForest"
        )
    return render_template("ranFor.html", title="Random Forest", form=form)


@app.route("/xgboost", methods=["GET", "POST"])
@login_required
def xgBoost():
    form = CheckForm()
    if form.validate_on_submit():
        return _handle_prediction(form, "xgboost", "XGBoost", "xgBoost")
    return render_template("xgboost.html", title="XGBoost", form=form)
