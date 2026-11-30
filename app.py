import os
import pickle
import pandas as pd
from flask import Flask, render_template, send_from_directory, request


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
RAW_DATASET = os.path.join(DATASET_DIR, 'placement_predict_50K_Raw.csv')

MODEL_PATH = os.path.join(BASE_DIR, 'models', 'placement_model.pkl')


# ── Helper Functions ─────────────────────────────────────────────


def get_images(folder_path):
    """Return a list of PNG image dicts from a folder."""
    images = []
    if os.path.exists(folder_path):
        for f in sorted(os.listdir(folder_path)):
            if f.lower().endswith('.png'):
                rel = os.path.relpath(
                    os.path.join(folder_path, f), OUTPUT_DIR
                ).replace('\\', '/')
                images.append({
                    'name': f.replace('.png', '').replace('_', ' '),
                    'path': rel,
                })
    return images


def read_csv_safe(path, nrows=None):
    """Read a CSV file; return None on failure."""
    if os.path.exists(path):
        try:
            return pd.read_csv(path, nrows=nrows)
        except Exception:
            return None
    return None


def read_text_safe(path):
    """Read a text file; return None on failure."""
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        except Exception:
            return None
    return None


def count_csv_rows(path):
    """Fast row count for a CSV (excluding the header)."""
    try:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            return sum(1 for _ in f) - 1
    except Exception:
        return 0


def load_model_data(folder_name, model_name, tag):
    """Walk a model-output folder and collect tables, images, texts."""
    base = os.path.join(OUTPUT_DIR, folder_name)
    if not os.path.exists(base):
        return None

    result = {
        'name': model_name,
        'tag': tag,
        'id': folder_name.replace(' ', '_'),
        'tables': [],
        'images': [],
        'texts': [],
    }

    for root, _dirs, files in os.walk(base):
        for f in sorted(files):
            fp = os.path.join(root, f)
            rel = os.path.relpath(fp, OUTPUT_DIR).replace('\\', '/')

            if f.lower().endswith('.png'):
                result['images'].append({
                    'name': f.replace('.png', '').replace('_', ' '),
                    'path': rel,
                })
            elif f.lower().endswith('.csv'):
                df = read_csv_safe(fp)
                if df is not None and len(df) <= 50:
                    result['tables'].append({
                        'title': f.replace('.csv', '').replace('_', ' ').title(),
                        'html': df.round(4).to_html(
                            classes='data-table', index=False, border=0
                        ),
                    })
            elif f.lower().endswith('.txt'):
                content = read_text_safe(fp)
                if content:
                    result['texts'].append({
                        'title': f.replace('.txt', '').replace('_', ' ').title(),
                        'content': content,
                    })

    return result


# ── Route: serve output images / files ───────────────────────────


@app.route('/output/<path:filename>')
def output_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)


# ── Page Routes ──────────────────────────────────────────────────


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html")


# ── Dataset ──────────────────────────────────────────────────────


@app.route("/dataset")
def dataset():
    df = pd.read_csv(RAW_DATASET)
    info = {
        'rows': df.shape[0],
        'cols': df.shape[1],
        'columns': list(df.columns),
        'dtypes': df.dtypes.astype(str).to_dict(),
        'missing': {c: int(v) for c, v in df.isnull().sum().items() if v > 0},
        'total_missing': int(df.isnull().sum().sum()),
        'duplicates': int(df.duplicated().sum()),
        'head': df.head(10).to_html(
            classes='data-table', index=False, border=0
        ),
        'describe': df.describe().round(2).to_html(
            classes='data-table', border=0
        ),
    }
    return render_template("dataset.html", info=info)


# ── Preprocessing ────────────────────────────────────────────────


@app.route("/preprocessing")
def preprocessing():
    file_list = [
        ('clean_del_mean_model_M2.csv',
         'Missing Value Handling (Delete / Mean / Model Imputer)'),
        ('clean_label_encode_M2.csv', 'Label Encoding'),
        ('clean_one_hot_encoding_M2.csv', 'One-Hot Encoding'),
        ('clean_ordinal_encode_M2.csv', 'Ordinal Encoding'),
        ('clean_target_encode_M2.csv', 'Target Encoding'),
        ('clean_embedded_encode_M2.csv', 'Embedding Encoding'),
        ('clean_minmax_stand_norma_M2.csv',
         'MinMax / Standardization / Normalization'),
        ('final_preprocess_M2.csv', 'Final Preprocessed Dataset'),
    ]

    steps = []
    for fname, title in file_list:
        path = os.path.join(DATASET_DIR, fname)
        df = read_csv_safe(path, nrows=5)
        if df is not None:
            rows = count_csv_rows(path)
            steps.append({
                'title': title,
                'filename': fname,
                'rows': rows,
                'cols': df.shape[1],
                'columns': list(df.columns),
                'head': df.to_html(
                    classes='data-table', index=False, border=0
                ),
            })

    return render_template("preprocessing.html", steps=steps)


# ── Visualization ────────────────────────────────────────────────


@app.route("/visualization")
def visualization():
    definitions = [
        ('EDA_Analysis_outputs',
         'Exploratory Data Analysis (EDA & Correlations)', 'EDA'),
        ('Linear_Regression_with_Metrics_M2',
         'Linear Regression with Metrics', 'M2'),
        ('Linear_Regression_CFNE_GD_Compare_M2',
         'Linear Regression (Closed-Form vs Gradient Descent)', 'M2'),
        ('Regularization_ridg_laso_elastic_outputs',
         'Regularization (Ridge, Lasso & Elastic Net)', 'M2'),
        ('Logistic_Regression_Binary_Classify_M2',
         'Logistic Regression (Binary Classification)', 'M2'),
        ('Decision_Tree_Classifier_M3_Outputs',
         'Decision Tree Classifier', 'M3'),
        ('Random_Forest_Tree_M3_Outputs',
         'Random Forest Classifier', 'M3'),
        ('AdaBoost_Classfier_M3_Outputs',
         'AdaBoost Classifier', 'M3'),
        ('K_Means_K++Means_Elbow_Silhoute_M4_Outputs',
         'K-Means & K-Means++ Clustering', 'M4'),
        ('Hierarchical_Clust_Agglome_Divisive_M4_Outputs',
         'Hierarchical Clustering (Agglomerative & Divisive)', 'M4'),
        ('DBSCAN_Pre_Processed_dataset_M4_outputs',
         'DBSCAN Density-Based Clustering', 'M4'),
        ('PCA_M4_Outputs',
         'PCA (Principal Component Analysis)', 'M4'),
        ('t-SNE_M4_outputs',
         't-SNE Manifold Visualization', 'M4'),
        ('Anomoly_Detec_Isolation_Forest_M4_outputs',
         'Isolation Forest (Anomaly Detection)', 'M4'),
        ('CV_DT_All_Classifi_Regres_Metrics_M5_outputs',
         'Cross-Validation Decision Tree (Comprehensive Metrics)', 'M5'),
    ]

    algorithms = []
    total_graphs = 0
    total_tables = 0

    for folder, name, tag in definitions:
        data = load_model_data(folder, name, tag)
        if data and (data['images'] or data['tables']):
            # Filter EDA to key high-value charts so browser renders quickly
            if folder == 'EDA_Analysis_outputs':
                primary_keys = [
                    'correlation heatmap', 'missing values heatmap', 'target distribution',
                    'pairplot', 'sctterplot', 'cgpavsplacementstatus',
                    'internshipsvsplacementstatus', 'codingtestscorevsplacementstatus',
                    'aptitudetestscorevsplacementstatus', 'attendancepercentvsplacementstatus',
                    'softskillsratingvsplacementstatus', 'salary packagevsplacementstatus',
                    'univariate histogram', 'outlier'
                ]
                selected_imgs = []
                for img in data['images']:
                    nl = img['name'].lower().replace(' ', '')
                    if any(k.replace(' ', '') in nl for k in primary_keys):
                        selected_imgs.append(img)
                if selected_imgs:
                    data['images'] = selected_imgs

            total_graphs += len(data['images'])
            total_tables += len(data['tables'])
            algorithms.append(data)

    return render_template(
        "visualization.html",
        algorithms=algorithms,
        total_graphs=total_graphs,
        total_tables=total_tables,
    )


# ── ML Models ────────────────────────────────────────────────────


@app.route("/models")
def models():
    definitions = [
        # --- M2: Linear & Regularization Models ---
        ('Linear_Regression_with_Metrics_M2',
         'Linear Regression with Metrics', 'M2'),
        ('Linear_Regression_CFNE_GD_Compare_M2',
         'Linear Regression (Closed-Form vs Gradient Descent)', 'M2'),
        ('Regularization_ridg_laso_elastic_outputs',
         'Regularization (Ridge, Lasso & Elastic Net)', 'M2'),
        ('Logistic_Regression_Binary_Classify_M2',
         'Logistic Regression (Binary Classification)', 'M2'),
        ('Multinomial_Logistic_Regre_for_Multiclass_M2',
         'Multinomial Logistic Regression (Multi-Class)', 'M2'),

        # --- M3: Tree-Based Ensembles ---
        ('Decision_Tree_Classifier_M3_Outputs',
         'Decision Tree Classifier', 'M3'),
        ('Random_Forest_Tree_M3_Outputs',
         'Random Forest Classifier', 'M3'),
        ('AdaBoost_Classfier_M3_Outputs',
         'AdaBoost Classifier', 'M3'),

        # --- M4: Unsupervised Learning & Anomaly Detection ---
        ('K_Means_K++Means_Elbow_Silhoute_M4_Outputs',
         'K-Means & K-Means++ Clustering', 'M4'),
        ('Hierarchical_Clust_Agglome_Divisive_M4_Outputs',
         'Hierarchical Clustering (Agglomerative / Divisive)', 'M4'),
        ('DBSCAN_Pre_Processed_dataset_M4_outputs',
         'DBSCAN Density-Based Clustering', 'M4'),
        ('PCA_M4_Outputs',
         'PCA (Principal Component Analysis)', 'M4'),
        ('t-SNE_M4_outputs',
         't-SNE Manifold Visualization', 'M4'),
        ('Anomoly_Detec_Isolation_Forest_M4_outputs',
         'Anomaly Detection (Isolation Forest)', 'M4'),

        # --- M5: Cross-Validation & Model Evaluation ---
        ('CV_DT_All_Classifi_Regres_Metrics_M5_outputs',
         'Cross-Validation Decision Tree (Comprehensive Metrics)', 'M5'),
    ]

    models_data = []
    for folder, name, tag in definitions:
        data = load_model_data(folder, name, tag)
        if data:
            models_data.append(data)

    return render_template("models.html", models_data=models_data, total_models=len(models_data))


# ── Prediction ───────────────────────────────────────────────────

_prediction_model = None


def get_prediction_model():
    global _prediction_model
    if _prediction_model is None and os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                _prediction_model = pickle.load(f)
        except Exception as e:
            print(f"Error loading prediction model: {e}")
    return _prediction_model


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    result = None
    form_data = {
        'gender': 'Male',
        'city': 'Mumbai',
        'college_tier': 'Tier2',
        'stream': 'CS',
        'specialisation': 'DataScience',
        'hostel': 'No',
        'history_of_backlogs': 'No',
        'cgpa': 7.8,
        'attendance': 82.0,
        'internships': 1,
        'projects': 2,
        'workshops': 2,
        'certifications': 1,
        'publications': 0,
        'aptitude_score': 72.0,
        'soft_skills': 3.5,
        'coding_score': 75.0,
        'mock_interview': 72.0,
        'extracurricular': 1,
    }

    if request.method == "POST":
        form_data['gender'] = request.form.get("gender", "Male")
        form_data['city'] = request.form.get("city", "Mumbai")
        form_data['college_tier'] = request.form.get("college_tier", "Tier2")
        form_data['stream'] = request.form.get("stream", "CS")
        form_data['specialisation'] = request.form.get("specialisation", "DataScience")
        form_data['hostel'] = request.form.get("hostel", "No")
        form_data['history_of_backlogs'] = request.form.get("history_of_backlogs", "No")

        try:
            form_data['cgpa'] = float(request.form.get("cgpa", 7.8))
        except (ValueError, TypeError):
            form_data['cgpa'] = 7.8

        try:
            form_data['attendance'] = float(request.form.get("attendance", 82.0))
        except (ValueError, TypeError):
            form_data['attendance'] = 82.0

        try:
            form_data['internships'] = int(request.form.get("internships", 1))
        except (ValueError, TypeError):
            form_data['internships'] = 1

        try:
            form_data['projects'] = int(request.form.get("projects", 2))
        except (ValueError, TypeError):
            form_data['projects'] = 2

        try:
            form_data['workshops'] = int(request.form.get("workshops", 2))
        except (ValueError, TypeError):
            form_data['workshops'] = 2

        try:
            form_data['certifications'] = int(request.form.get("certifications", 1))
        except (ValueError, TypeError):
            form_data['certifications'] = 1

        try:
            form_data['publications'] = int(request.form.get("publications", 0))
        except (ValueError, TypeError):
            form_data['publications'] = 0

        try:
            form_data['aptitude_score'] = float(request.form.get("aptitude_score", 72.0))
        except (ValueError, TypeError):
            form_data['aptitude_score'] = 72.0

        try:
            form_data['soft_skills'] = float(request.form.get("soft_skills", 3.5))
        except (ValueError, TypeError):
            form_data['soft_skills'] = 3.5

        try:
            form_data['coding_score'] = float(request.form.get("coding_score", 75.0))
        except (ValueError, TypeError):
            form_data['coding_score'] = 75.0

        try:
            form_data['mock_interview'] = float(request.form.get("mock_interview", 72.0))
        except (ValueError, TypeError):
            form_data['mock_interview'] = 72.0

        try:
            form_data['extracurricular'] = int(request.form.get("extracurricular", 1))
        except (ValueError, TypeError):
            form_data['extracurricular'] = 1

        # Derive CGPA Tier
        cgpa_val = form_data['cgpa']
        if cgpa_val >= 8.0:
            cgpa_tier = "High"
        elif cgpa_val >= 6.0:
            cgpa_tier = "Mid"
        else:
            cgpa_tier = "Low"

        # Build feature dataframe
        input_record = {
            'Gender': form_data['gender'],
            'City': form_data['city'],
            'CollegeTier': form_data['college_tier'],
            'Stream': form_data['stream'],
            'Specialisation': form_data['specialisation'],
            'Hostel': form_data['hostel'],
            'HistoryOfBacklogs': form_data['history_of_backlogs'],
            'SGPA_Sem1': cgpa_val,
            'SGPA_Sem2': cgpa_val,
            'SGPA_Sem3': cgpa_val,
            'SGPA_Sem4': cgpa_val,
            'SGPA_Sem5': cgpa_val,
            'SGPA_Sem6': cgpa_val,
            'SGPA_Sem7': cgpa_val,
            'SGPA_Sem8': cgpa_val,
            'CGPA': cgpa_val,
            'AttendancePercent': form_data['attendance'],
            'Internships': form_data['internships'],
            'Projects': form_data['projects'],
            'Workshops': form_data['workshops'],
            'Certifications': form_data['certifications'],
            'Publications': form_data['publications'],
            'AptitudeTestScore': form_data['aptitude_score'],
            'SoftSkillsRating': form_data['soft_skills'],
            'CodingTestScore': form_data['coding_score'],
            'MockInterviewScore': form_data['mock_interview'],
            'ExtraCurricular': form_data['extracurricular'],
            'CGPA_Tier': cgpa_tier,
            'IsAnomaly': 0,
        }

        model = get_prediction_model()
        if model is not None:
            input_df = pd.DataFrame([input_record])
            pred_val = int(model.predict(input_df)[0])
            proba = model.predict_proba(input_df)[0]
            prob_placed = round(float(proba[1]) * 100, 1)
            prob_not_placed = round(float(proba[0]) * 100, 1)
        else:
            # Fallback heuristic if model is unavailable
            score = (
                (cgpa_val / 10.0) * 0.35 +
                (form_data['coding_score'] / 100.0) * 0.25 +
                (form_data['aptitude_score'] / 100.0) * 0.15 +
                (form_data['internships'] > 0) * 0.15 +
                (form_data['history_of_backlogs'] == 'No') * 0.10
            )
            pred_val = 1 if score >= 0.58 else 0
            prob_placed = round(min(max(score * 100, 5.0), 98.0), 1)
            prob_not_placed = round(100.0 - prob_placed, 1)

        # Status badge & messages
        if prob_placed >= 75:
            status_label = "Placed - High Probability"
            status_class = "success"
            status_icon = "🎉"
            status_msg = "Outstanding profile! You have a very high chance of clearing campus placements."
        elif prob_placed >= 50:
            status_label = "Placed - Moderate Probability"
            status_class = "warning"
            status_icon = "⚖️"
            status_msg = "Competitive profile! Targeted preparation in weak areas will solidify your selection."
        else:
            status_label = "Not Placed - Needs Improvement"
            status_class = "danger"
            status_icon = "⚠️"
            status_msg = "Your profile requires immediate attention on key placement parameters."

        # Actionable recommendations
        recs = []
        if form_data['history_of_backlogs'] == "Yes":
            recs.append("Priority: Clear any active or past backlogs as most premier recruiters require 0 backlogs.")
        if cgpa_val < 7.0:
            recs.append(f"Academic: CGPA is {cgpa_val}. Aim to bring it above 7.0 or 7.5 to satisfy top recruitment eligibility cutoffs.")
        if form_data['internships'] == 0:
            recs.append("Experience: Complete at least 1-2 summer internships or industrial trainings to showcase real-world exposure.")
        if form_data['coding_score'] < 65:
            recs.append(f"Technical: Coding score is {form_data['coding_score']}%. Practice Data Structures & Algorithms regularly on LeetCode/HackerRank.")
        if form_data['projects'] < 2:
            recs.append("Portfolio: Build at least 2 complete, well-documented projects and showcase them on GitHub.")
        if form_data['mock_interview'] < 70:
            recs.append(f"Interviews: Mock interview score is {form_data['mock_interview']}%. Practice technical mock interviews and HR communication rounds.")
        if form_data['certifications'] == 0:
            recs.append(f"Upskilling: Earn verified certifications in {form_data['specialisation']} to validate your practical skills.")
        if not recs:
            recs.append("Profile Excellence: Your profile demonstrates strong performance across all academic and skill metrics. Keep revising fundamentals!")

        result = {
            'prediction': pred_val,
            'status_label': status_label,
            'status_class': status_class,
            'status_icon': status_icon,
            'status_msg': status_msg,
            'prob_placed': prob_placed,
            'prob_not_placed': prob_not_placed,
            'recommendations': recs,
        }

    return render_template("prediction.html", result=result, form=form_data)


# ── Dashboard ────────────────────────────────────────────────────


@app.route("/dashboard")
def dashboard():
    # --- dataset summary ---
    df = pd.read_csv(RAW_DATASET)
    placed = int(df['PlacementStatus'].sum()) if 'PlacementStatus' in df.columns else 0
    total = df.shape[0]
    ds_info = {
        'total': total,
        'placed': placed,
        'not_placed': total - placed,
        'percentage': round(placed / total * 100, 1) if total else 0,
    }

    # --- model comparison table ---
    metrics_sources = [
        ('Decision_Tree_Classifier_M3_Outputs/metrics/decision_tree_metrics.csv',
         'Decision Tree', 'M3'),
        ('Random_Forest_Tree_M3_Outputs/metrics/random_forest_metrics.csv',
         'Random Forest', 'M3'),
        ('AdaBoost_Classfier_M3_Outputs/metrics/adaboost_metrics.csv',
         'AdaBoost', 'M3'),
    ]

    model_comparison = []
    for path, name, tag in metrics_sources:
        dm = read_csv_safe(os.path.join(OUTPUT_DIR, path))
        if dm is not None:
            row = {'model': name, 'tag': tag}
            for _, r in dm.iterrows():
                key = r['Metric'].lower().replace(' ', '_')
                row[key] = round(r['Percentage'], 2)
            model_comparison.append(row)

    # CV Decision Tree (M5) – different CSV format
    cv = read_csv_safe(
        os.path.join(OUTPUT_DIR,
                     'CV_DT_All_Classifi_Regres_Metrics_M5_outputs',
                     'performance_results.csv')
    )
    if cv is not None:
        row = {'model': 'CV Decision Tree', 'tag': 'M5'}
        for _, r in cv.iterrows():
            key = r['Metric'].lower().replace(' ', '_').replace('-', '_')
            val = r['Score']
            row[key] = round(val * 100, 2) if val <= 1 else round(val, 2)
        model_comparison.append(row)

    # Ensure all models have default keys for safe rendering
    for m in model_comparison:
        m.setdefault('accuracy', None)
        m.setdefault('precision', None)
        m.setdefault('recall', None)
        m.setdefault('f1_score', None)

    # Find model with highest accuracy safely
    valid_acc = [m for m in model_comparison if m.get('accuracy') is not None]
    best_model = max(valid_acc, key=lambda m: m['accuracy']) if valid_acc else None

    # Linear Regression metrics
    lr = read_csv_safe(
        os.path.join(OUTPUT_DIR,
                     'Linear_Regression_with_Metrics_M2',
                     'linear_regression_metrics.csv')
    )
    lr_html = None
    if lr is not None:
        lr_html = lr.round(4).to_html(
            classes='data-table', index=False, border=0
        )

    return render_template(
        "dashboard.html",
        ds_info=ds_info,
        model_comparison=model_comparison,
        best_model=best_model,
        lr_html=lr_html,
    )


# ── Reports ──────────────────────────────────────────────────────


@app.route("/reports")
def reports():
    # Classification report texts
    report_files = [
        ('Decision_Tree_Classifier_M3_Outputs/metrics/classification_report.txt',
         'Decision Tree Classification Report'),
        ('Random_Forest_Tree_M3_Outputs/metrics/classification_report.txt',
         'Random Forest Classification Report'),
        ('AdaBoost_Classfier_M3_Outputs/metrics/classification_report.txt',
         'AdaBoost Classification Report'),
        ('CV_DT_All_Classifi_Regres_Metrics_M5_outputs/classification_report.txt',
         'Cross-Validation Decision Tree Report'),
    ]

    reports_data = []
    for path, title in report_files:
        content = read_text_safe(os.path.join(OUTPUT_DIR, path))
        if content:
            reports_data.append({'title': title, 'content': content})

    # Feature-importance tables
    fi_sources = [
        ('Random_Forest_Tree_M3_Outputs/feature_importance/feature_importance.csv',
         'Random Forest Feature Importance'),
        ('AdaBoost_Classfier_M3_Outputs/feature_importance/feature_importance.csv',
         'AdaBoost Feature Importance'),
        ('CV_DT_All_Classifi_Regres_Metrics_M5_outputs/feature_importance.csv',
         'CV Decision Tree Feature Importance'),
    ]

    feature_tables = []
    for path, title in fi_sources:
        df = read_csv_safe(os.path.join(OUTPUT_DIR, path))
        if df is not None:
            feature_tables.append({
                'title': title,
                'html': df.round(4).to_html(
                    classes='data-table', index=False, border=0
                ),
            })

    # Feature-importance images
    fi_img_sources = [
        ('Random_Forest_Tree_M3_Outputs/feature_importance', 'Random Forest'),
        ('AdaBoost_Classfier_M3_Outputs/feature_importance', 'AdaBoost'),
        ('CV_DT_All_Classifi_Regres_Metrics_M5_outputs', 'CV Decision Tree'),
    ]

    fi_images = []
    for folder, model in fi_img_sources:
        for img in get_images(os.path.join(OUTPUT_DIR, folder)):
            if 'feature' in img['name'].lower():
                img['model'] = model
                fi_images.append(img)

    # Confusion-matrix images
    cm_images = []
    cm_sources = [
        ('Decision_Tree_Classifier_M3_Outputs/confusion_matrix', 'Decision Tree'),
        ('Random_Forest_Tree_M3_Outputs/confusion_matrix', 'Random Forest'),
        ('AdaBoost_Classfier_M3_Outputs/confusion_matrix', 'AdaBoost'),
        ('CV_DT_All_Classifi_Regres_Metrics_M5_outputs', 'CV Decision Tree'),
    ]
    for folder, model in cm_sources:
        for img in get_images(os.path.join(OUTPUT_DIR, folder)):
            if 'confusion' in img['name'].lower():
                img['model'] = model
                cm_images.append(img)

    return render_template(
        "reports.html",
        reports=reports_data,
        feature_tables=feature_tables,
        fi_images=fi_images,
        cm_images=cm_images,
    )


@app.route("/contact")
def contact():
    return render_template("contact.html")


if __name__ == "__main__":
    app.run(debug=True)
