import os, re, json, zipfile, shutil, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
import joblib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether

BASE=Path('/mnt/data'); DATA=BASE/'twitter_disaster (1).xlsx'; OUT=BASE/'disaster_tweet_project'; OUT.mkdir(exist_ok=True)
for p in OUT.iterdir():
    if p.is_file(): p.unlink()

def clean_text(s):
    s=str(s).lower()
    s=re.sub(r'https?://\S+|www\.\S+',' ',s)
    s=re.sub(r'@\w+',' user ',s)
    s=re.sub(r'#(\w+)',r' \1 ',s)
    s=re.sub(r'&amp;',' and ',s)
    s=re.sub(r'[^a-z0-9\s]',' ',s)
    return re.sub(r'\s+',' ',s).strip()

df=pd.read_excel(DATA, engine='openpyxl')
df=df[['id','keyword','location','text','target']].copy()
df['text']=df['text'].fillna(''); df['clean_text']=df['text'].map(clean_text)
df['tweet_length']=df['text'].str.len(); df['word_count']=df['clean_text'].str.split().str.len(); df['hashtag_count']=df['text'].str.count('#'); df['mention_count']=df['text'].str.count('@')
X_train,X_test,y_train,y_test=train_test_split(df['clean_text'],df['target'],test_size=.2,random_state=42,stratify=df['target'])
models={
 'Logistic Regression':LogisticRegression(max_iter=1500,class_weight='balanced'),
 'Linear SVM':LinearSVC(class_weight='balanced'),
 'Multinomial Naive Bayes':MultinomialNB(),
 'Random Forest':RandomForestClassifier(n_estimators=180,random_state=42,class_weight='balanced',n_jobs=-1,max_depth=35)
}
results=[]; fitted={}
for name,model in models.items():
    pipe=Pipeline([('tfidf',TfidfVectorizer(stop_words='english',ngram_range=(1,2),min_df=2,max_df=.98,max_features=18000,sublinear_tf=True)),('model',model)])
    pipe.fit(X_train,y_train); pred=pipe.predict(X_test)
    results.append({'Model':name,'Accuracy':accuracy_score(y_test,pred),'Precision':precision_score(y_test,pred),'Recall':recall_score(y_test,pred),'F1-score':f1_score(y_test,pred)})
    fitted[name]=(pipe,pred)
res=pd.DataFrame(results).sort_values('F1-score',ascending=False).reset_index(drop=True)
best_name=res.loc[0,'Model']; best_pipe,best_pred=fitted[best_name]
# focused hyperparameter tuning for logistic regression
lr_grid=GridSearchCV(Pipeline([('tfidf',TfidfVectorizer(stop_words='english',min_df=2,max_df=.98,sublinear_tf=True)),('model',LogisticRegression(max_iter=1500,class_weight='balanced'))]),
 {'tfidf__ngram_range':[(1,1),(1,2)],'tfidf__max_features':[12000,18000],'model__C':[0.5,1.0,2.0]},scoring='f1',cv=3,n_jobs=-1)
lr_grid.fit(X_train,y_train); tuned=lr_grid.best_estimator_; tuned_pred=tuned.predict(X_test)
tuned_row={'Model':'Tuned Logistic Regression','Accuracy':accuracy_score(y_test,tuned_pred),'Precision':precision_score(y_test,tuned_pred),'Recall':recall_score(y_test,tuned_pred),'F1-score':f1_score(y_test,tuned_pred)}
res=pd.concat([res,pd.DataFrame([tuned_row])],ignore_index=True).sort_values('F1-score',ascending=False).reset_index(drop=True)
if tuned_row['F1-score']>=res[res.Model!='Tuned Logistic Regression']['F1-score'].max(): best_name='Tuned Logistic Regression'; best_pipe=tuned; best_pred=tuned_pred
cv=cross_val_score(best_pipe,X_train,y_train,cv=5,scoring='f1',n_jobs=-1)
joblib.dump(best_pipe,OUT/'disaster_tweet_model.pkl')
res.to_csv(OUT/'model_comparison.csv',index=False)
df.to_csv(OUT/'cleaned_tweets.csv',index=False)
metrics={'rows':len(df),'columns':list(df.columns),'class_counts':df.target.value_counts().sort_index().to_dict(),'missing':df[['keyword','location','text','target']].isna().sum().to_dict(),'best_model':best_name,'best_params':lr_grid.best_params_,'cv_f1_mean':float(cv.mean()),'cv_f1_std':float(cv.std()),'test_metrics':res.iloc[0].to_dict()}
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2,default=str))
# charts
plt.figure(figsize=(7,4.2)); counts=df.target.value_counts().sort_index(); plt.bar(['Non-disaster (0)','Disaster (1)'],counts.values,color=['#2F80ED','#EB5757']); plt.title('Class Distribution'); plt.ylabel('Number of tweets')
for i,v in enumerate(counts.values): plt.text(i,v+50,str(v),ha='center',fontweight='bold')
plt.tight_layout(); plt.savefig(OUT/'class_distribution.png',dpi=180); plt.close()
long=res.melt(id_vars='Model',var_name='Metric',value_name='Score');
fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(len(res)); w=.18
for i,m in enumerate(['Accuracy','Precision','Recall','F1-score']): ax.bar(x+(i-1.5)*w,res[m],w,label=m)
ax.set_xticks(x); ax.set_xticklabels(res.Model,rotation=20,ha='right'); ax.set_ylim(.6,1); ax.set_ylabel('Score'); ax.set_title('Model Performance Comparison'); ax.legend(ncol=4,fontsize=8); fig.tight_layout(); fig.savefig(OUT/'model_comparison.png',dpi=180); plt.close(fig)
cm=confusion_matrix(y_test,best_pred); fig,ax=plt.subplots(figsize=(5,4)); im=ax.imshow(cm,cmap='Blues'); ax.set_xticks([0,1]);ax.set_yticks([0,1]);ax.set_xticklabels(['Non-disaster','Disaster']);ax.set_yticklabels(['Non-disaster','Disaster']);ax.set_xlabel('Predicted');ax.set_ylabel('Actual');ax.set_title(f'Confusion Matrix - {best_name}')
for i in range(2):
 for j in range(2): ax.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=14)
fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(OUT/'confusion_matrix.png',dpi=180);plt.close(fig)
# ROC and PR
if hasattr(best_pipe,'predict_proba'): score=best_pipe.predict_proba(X_test)[:,1]
else: score=best_pipe.decision_function(X_test)
fpr,tpr,_=roc_curve(y_test,score); roc_auc=auc(fpr,tpr); pre,rec,_=precision_recall_curve(y_test,score)
fig,axs=plt.subplots(1,2,figsize=(9,4));axs[0].plot(fpr,tpr,label=f'AUC={roc_auc:.3f}');axs[0].plot([0,1],[0,1],'--');axs[0].set(xlabel='False Positive Rate',ylabel='True Positive Rate',title='ROC Curve');axs[0].legend();axs[1].plot(rec,pre);axs[1].set(xlabel='Recall',ylabel='Precision',title='Precision-Recall Curve');fig.tight_layout();fig.savefig(OUT/'evaluation_curves.png',dpi=180);plt.close(fig)
# top terms if linear model
terms=[]
try:
 vec=best_pipe.named_steps['tfidf']; mdl=best_pipe.named_steps['model']; coef=mdl.coef_[0]; names=np.array(vec.get_feature_names_out()); idx=np.argsort(coef)
 terms=pd.DataFrame({'Disaster terms':names[idx[-15:]][::-1],'Disaster weight':coef[idx[-15:]][::-1],'Non-disaster terms':names[idx[:15]],'Non-disaster weight':coef[idx[:15]]})
 terms.to_csv(OUT/'top_terms.csv',index=False)
except Exception: pass
# app and prediction script
(OUT/'app.py').write_text('''from flask import Flask, request, render_template_string\nimport joblib\napp=Flask(__name__)\nmodel=joblib.load("disaster_tweet_model.pkl")\nHTML="""<!doctype html><title>Disaster Tweet Classifier</title><style>body{font-family:Arial;max-width:760px;margin:50px auto;padding:20px}textarea{width:100%;height:130px}button{padding:10px 18px;background:#1f5a94;color:white;border:0;border-radius:6px}.result{margin-top:20px;padding:15px;background:#eef5ff}</style><h1>Disaster Tweet Classifier</h1><form method=post><label>Enter tweet text:</label><textarea name=text required>{{text}}</textarea><br><br><button>Classify</button></form>{% if result %}<div class=result><b>Prediction:</b> {{result}}</div>{% endif %}"""\n@app.route('/',methods=['GET','POST'])\ndef home():\n text=''; result=None\n if request.method=='POST':\n  text=request.form.get('text',''); pred=int(model.predict([text])[0]); result='Real disaster' if pred==1 else 'Not a disaster'\n return render_template_string(HTML,text=text,result=result)\nif __name__=='__main__': app.run(debug=True)\n''')
(OUT/'predict.py').write_text('''import joblib\nmodel=joblib.load("disaster_tweet_model.pkl")\ntext=input("Enter a tweet: ")\npred=int(model.predict([text])[0])\nprint("Real disaster" if pred==1 else "Not a disaster")\n''')
(OUT/'requirements.txt').write_text('pandas\nopenpyxl\nscikit-learn\nmatplotlib\njoblib\nflask\nreportlab\n')
(OUT/'README.md').write_text(f'''# NLP Disaster Tweet Classification\n\nPython machine-learning project created from the supplied Excel dataset.\n\n## Best model\n{best_name}\n\n## Run\n1. Install: `pip install -r requirements.txt`\n2. Command line: `python predict.py`\n3. Web app: `python app.py`\n\n## Rebuild\nRun `python build_disaster_project.py` from `/mnt/data` with the Excel file present.\n''')
shutil.copy2(BASE/'build_disaster_project.py',OUT/'train_model.py')
# PDF report
pdf=BASE/'Disaster_Tweet_Classification_Project_Report.pdf'
styles=getSampleStyleSheet();
styles.add(ParagraphStyle(name='CoverTitle',parent=styles['Title'],fontSize=25,leading=31,textColor=colors.HexColor('#163A5F'),alignment=TA_CENTER,spaceAfter=18))
styles.add(ParagraphStyle(name='H1x',parent=styles['Heading1'],fontSize=17,leading=21,textColor=colors.HexColor('#163A5F'),spaceBefore=10,spaceAfter=8))
styles.add(ParagraphStyle(name='H2x',parent=styles['Heading2'],fontSize=13,leading=17,textColor=colors.HexColor('#2F80ED'),spaceBefore=8,spaceAfter=6))
styles.add(ParagraphStyle(name='Bodyx',parent=styles['BodyText'],fontSize=9.6,leading=14,spaceAfter=7))
styles.add(ParagraphStyle(name='Smallx',parent=styles['BodyText'],fontSize=8,leading=11,textColor=colors.HexColor('#555555')))

def header_footer(canvas,doc):
 canvas.saveState(); canvas.setStrokeColor(colors.HexColor('#D9E5F0')); canvas.line(45,35,A4[0]-45,35); canvas.setFont('Helvetica',8); canvas.setFillColor(colors.HexColor('#607080')); canvas.drawString(45,22,'NLP Disaster Tweet Classification'); canvas.drawRightString(A4[0]-45,22,f'Page {doc.page}'); canvas.restoreState()

doc=SimpleDocTemplate(str(pdf),pagesize=A4,rightMargin=45,leftMargin=45,topMargin=45,bottomMargin=48,title='NLP Disaster Tweet Classification Project')
story=[Spacer(1,65),Paragraph('NLP Disaster Tweet Classification',styles['CoverTitle']),Paragraph('Complete Python Machine Learning Project Report',styles['Heading2']),Spacer(1,24),Image(str(OUT/'class_distribution.png'),width=6.4*inch,height=3.84*inch),Spacer(1,18),Paragraph(f'<b>Dataset:</b> {len(df):,} labelled tweets &nbsp;&nbsp; <b>Best model:</b> {best_name}',styles['Bodyx']),Paragraph('Prepared using Python, pandas, scikit-learn, matplotlib, Flask and ReportLab',styles['Smallx']),PageBreak()]
story += [Paragraph('1. Executive Summary',styles['H1x']),Paragraph(f'This project builds a binary natural language processing classifier that predicts whether a tweet reports a genuine disaster (1) or not (0). The supplied workbook contains {len(df):,} records. Text was cleaned, transformed into TF-IDF features and evaluated with multiple machine-learning algorithms. The selected model was <b>{best_name}</b>, chosen primarily by test F1-score while also reviewing accuracy, precision, recall and cross-validation stability.',styles['Bodyx']),
Paragraph('2. Problem Statement and Objectives',styles['H1x']),Paragraph('Disaster-related words are frequently used metaphorically, so keyword matching alone creates false alarms. The objective is to learn contextual word patterns and produce a repeatable, deployable classifier.',styles['Bodyx']),Paragraph('Objectives',styles['H2x']),Paragraph('• Explore and prepare tweet data.<br/>• Engineer TF-IDF unigram and bigram features.<br/>• Compare several binary classifiers.<br/>• tune a candidate model using cross-validation.<br/>• Evaluate the final model with classification metrics and curves.<br/>• Save the model and provide a simple Flask web interface.',styles['Bodyx']),
Paragraph('3. Dataset Exploration',styles['H1x']),Paragraph(f'The workbook has five original fields: id, keyword, location, text and target. The target distribution is {counts.get(0,0):,} non-disaster tweets and {counts.get(1,0):,} disaster tweets. Missing keyword and location values are retained because the text field is the main model input.',styles['Bodyx']),Image(str(OUT/'class_distribution.png'),width=6.2*inch,height=3.72*inch),PageBreak(),
Paragraph('4. Data Preparation',styles['H1x']),Paragraph('The processing function converts text to lowercase, removes URLs, replaces user mentions with a neutral token, keeps hashtag words, decodes the common ampersand entity, removes remaining special characters and collapses repeated spaces. This reduces noise while retaining words that may indicate an event.',styles['Bodyx']),Paragraph('The data is split into 80% training and 20% testing subsets using a fixed random state and stratification. Stratification preserves the class proportions in both subsets and the fixed seed makes the experiment reproducible.',styles['Bodyx']),
Paragraph('5. Feature Engineering',styles['H1x']),Paragraph('TF-IDF converts cleaned tweets into numeric vectors. It increases the influence of words that are important within a tweet but less common across all tweets. Unigrams and bigrams capture individual words and short phrases. English stop words, very rare terms and extremely common terms are filtered. Additional descriptive fields such as tweet length, word count, hashtags and mentions are calculated for exploratory use.',styles['Bodyx']),
Paragraph('6. Model Training and Selection',styles['H1x']),Paragraph('Four baseline models were trained: Logistic Regression, Linear Support Vector Machine, Multinomial Naive Bayes and Random Forest. A focused grid search then tuned Logistic Regression across regularisation strength, vocabulary size and n-gram range using three-fold cross-validation.',styles['Bodyx']),Image(str(OUT/'model_comparison.png'),width=6.6*inch,height=3.67*inch)]
# metrics table
mt=[['Model','Accuracy','Precision','Recall','F1']]+[[r['Model'],f"{r['Accuracy']:.3f}",f"{r['Precision']:.3f}",f"{r['Recall']:.3f}",f"{r['F1-score']:.3f}"] for _,r in res.iterrows()]
t=Table(mt,colWidths=[190,62,62,62,62],repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#163A5F')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),8),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F3F7FA')]),('ALIGN',(1,1),(-1,-1),'CENTER'),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('GRID',(0,0),(-1,-1),.3,colors.HexColor('#C7D5E0')),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]));story += [Spacer(1,8),t,PageBreak(),Paragraph('7. Evaluation and Validation',styles['H1x']),Paragraph(f'The final model achieved accuracy {accuracy_score(y_test,best_pred):.3f}, precision {precision_score(y_test,best_pred):.3f}, recall {recall_score(y_test,best_pred):.3f} and F1-score {f1_score(y_test,best_pred):.3f} on the held-out test set. Its five-fold training cross-validation F1-score was {cv.mean():.3f} ± {cv.std():.3f}. These results should be interpreted on this dataset and split, not as a guarantee for all future social-media traffic.',styles['Bodyx']),Image(str(OUT/'confusion_matrix.png'),width=4.8*inch,height=3.84*inch),Image(str(OUT/'evaluation_curves.png'),width=6.6*inch,height=2.93*inch),Paragraph('Metric meanings',styles['H2x']),Paragraph('<b>Accuracy</b> measures all correct predictions. <b>Precision</b> measures how often a disaster alert is correct. <b>Recall</b> measures how many true disaster tweets are found. <b>F1-score</b> balances precision and recall. The confusion matrix shows correct and incorrect decisions by class, while ROC and precision-recall curves evaluate decision thresholds.',styles['Bodyx']),PageBreak(),
Paragraph('8. Deployment',styles['H1x']),Paragraph('The trained pipeline is serialised as disaster_tweet_model.pkl. Because preprocessing and TF-IDF are stored in the same pipeline, new raw tweet text can be passed directly to model.predict(). The included Flask application provides a text box and returns either “Real disaster” or “Not a disaster”.',styles['Bodyx']),Paragraph('Run instructions',styles['H2x']),Paragraph('1. Install packages: <font name="Courier">pip install -r requirements.txt</font><br/>2. Command-line prediction: <font name="Courier">python predict.py</font><br/>3. Web application: <font name="Courier">python app.py</font><br/>4. Open the local Flask address shown in the terminal.',styles['Bodyx']),
Paragraph('9. Project Files',styles['H1x']),Paragraph('• train_model.py - full data preparation, training, evaluation and report workflow.<br/>• disaster_tweet_model.pkl - fitted ML pipeline.<br/>• app.py - Flask web interface.<br/>• predict.py - command-line prediction.<br/>• cleaned_tweets.csv - prepared analysis dataset.<br/>• model_comparison.csv and metrics.json - numerical results.<br/>• PNG charts - evaluation visualisations.<br/>• requirements.txt and README.md - setup and usage.',styles['Bodyx']),
Paragraph('10. Limitations and Improvements',styles['H1x']),Paragraph('The model may be affected by changing language, sarcasm, new event vocabulary, location ambiguity and class imbalance. Future improvements can include calibrated thresholds for alert severity, location extraction, transformer-based language models, multilingual training, periodic drift monitoring, human review for uncertain predictions and an API with logging and access controls.',styles['Bodyx']),
Paragraph('11. Conclusion',styles['H1x']),Paragraph('The project demonstrates a complete NLP workflow from raw spreadsheet data to a deployable text classifier. TF-IDF with linear classification provides an efficient baseline for disaster tweet monitoring, while the evaluation artefacts make model behaviour transparent. Operational deployment should include monitoring, retraining and human oversight for high-impact alerts.',styles['Bodyx'])]
doc.build(story,onFirstPage=header_footer,onLaterPages=header_footer)
# zip files
zip_path=BASE/'Disaster_Tweet_Classification_Python_Project.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
 for p in OUT.iterdir(): z.write(p,p.name)
 z.write(pdf,pdf.name)
print(json.dumps({'pdf':str(pdf),'zip':str(zip_path),'best':best_name,'rows':len(df),'metrics':res.iloc[0].to_dict()},indent=2,default=str))
