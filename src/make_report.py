"""Generate a paginated independent working paper from saved empirical outputs."""
from pathlib import Path
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether

root=Path(__file__).resolve().parents[1]
r=root/"results";m=json.loads((r/"metadata.json").read_text());metrics=pd.read_csv(r/"metrics.csv");cap=pd.read_csv(r/"capacity_capture.csv");boot=pd.read_csv(r/"paired_bootstrap.csv");imp=pd.read_csv(r/"permutation_importance.csv")
labels={"behavior_context":"Behavior/context","no_pagevalue":"No PageValues","full_analytics":"Full analytics","baseline":"Baseline"}
short={"Logistic regression":"Logistic","Random forest":"Random forest","Gradient boosting":"Gradient boost","Training prevalence":"Prevalence"}
sel=m["selected_model"]
ink=colors.HexColor("#292839");muted=colors.HexColor("#686477");accent=colors.HexColor("#675779");line=colors.HexColor("#dfdbe5")
styles=getSampleStyleSheet()
for name,sz,lead,font,col in [("PaperTitle",26,30,"Times-Roman",ink),("Kicker",9,13,"Helvetica-Bold",accent),("Section",17,21,"Times-Roman",accent),("Body2",9.8,14,"Helvetica",ink),("Small2",8.3,11.5,"Helvetica",muted),("Caption2",8.2,11,"Helvetica",muted)]:
 styles.add(ParagraphStyle(name,fontName=font,fontSize=sz,leading=lead,textColor=col,spaceAfter=7,alignment=TA_LEFT))
story=[]
def p(s,style="Body2"):story.append(Paragraph(s,styles[style]))
def h(s):p(s,"Section")
def img(name,width=470,height=None):
 path=r/name
 from PIL import Image as PI
 w,h=PI.open(path).size
 height=height or width*h/w
 story.append(Image(str(path),width=width,height=height))
def table(header,rows,widths):
 elems=[[Paragraph(str(c),styles["Small2"]) for c in header]]+[[Paragraph(str(c),styles["Body2"]) for c in row] for row in rows]
 t=Table(elems,colWidths=widths,hAlign="LEFT",repeatRows=1)
 t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#efebf3")),("LINEBELOW",(0,0),(-1,0),.7,line),("LINEBELOW",(0,1),(-1,-1),.3,line),("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),3),("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5)]))
 story.append(t);story.append(Spacer(1,8))
def page():story.append(PageBreak())
def f(x):return f"{x:.3f}"
def pct(x):return f"{100*x:.1f}%"
p("YENELUNE RESEARCH · INDEPENDENT WORKING PAPER · DECEMBER 2026","Kicker")
p("Predicting E-commerce Conversion Under Temporal Shift","PaperTitle")
p("A Feature-Availability and Probability Reliability Study","Section")
p("Prepared for Yenii · AI-assisted applied statistics research draft · Not peer reviewed","Small2")
h("Abstract")
p("This study examines whether conversion prediction remains useful when potentially transaction-related analytics are excluded. On 12,330 sessions from the openly licensed UCI Online Shoppers Purchasing Intention Dataset, logistic regression, random forest and gradient boosting are compared using a month-held-out design. Models are fitted on February-July observations, selected on August-September and tested on October-December. Three feature sets isolate the effect of including PageValues, BounceRates and ExitRates. The validation-selected conservative random forest achieves held-out average precision 0.305 and ROC AUC 0.670, versus a holdout prevalence of 20.7%. With all analytics, the same algorithm achieves AP 0.668 and AUC 0.846. The paired within-month bootstrap indicates a large difference conditional on the fitted models. The findings illustrate feature availability and temporal-shift trade-offs, not proof of real-time prediction or causal marketing uplift.")
h("Research questions")
p("<b>RQ1.</b> How well do session behavior and context predict purchase conversion on held-out months? <b>RQ2.</b> How much performance changes when page-level analytics are added? <b>RQ3.</b> Are estimated probabilities reliable, and what fraction of observed purchases can a capacity-limited ranking identify?")
h("Data and independent provenance")
table(["Data","Observations","Outcome"],[["All sessions",f"{m['n']:,}",f"{m['positives']:,} converted ({pct(m['prevalence'])})"],["Train",f"{m['train_n']:,}",f"{m['train_positive']:,} positives"],["Validation",f"{m['validation_n']:,}",f"{m['validation_positive']:,} positives"],["Holdout",f"{m['test_n']:,}",f"{m['test_positive']:,} positives"]],[147,115,233])
p("Source: Sakar and Kastro (2018), UCI dataset 468, CC BY 4.0. No private/group materials enter this study. Two public mirrors returned the same Git blob SHA; class counts match UCI. There are no missing values; 125 complete duplicate vectors are retained because the dataset describes separate sessions/users. Identical vectors are not proof of duplicated individuals.","Small2")
page()
h("1. Statistical design")
p("The dataset consists of 17 features and a binary realized conversion label, Revenue. Actual timestamps and event timing are unavailable; month labels are treated as ordered calendar groups. The observed dataset has no January or April rows. The design below is a held-out calendar-block approximation, not a timestamp-level prospective deployment evaluation.")
img("monthly_conversion.png",width=470)
p("Figure 1. Observed conversion fraction by month. Teal = training; gold = validation; purple = holdout. Seasonal and campaign differences may change base rates; data does not identify their causes.","Caption2")
table(["Feature specification","Available features","Purpose"],[
["Behavior/context (13)", "Page counts/durations, SpecialDay, browser/OS/region/traffic/visitor type, weekend.","Conservative baseline; still aggregate session features."],
["No PageValues (15)","Conservative + BounceRates and ExitRates.","Examine the additional page-level engagement rates."],
["Full analytics (16)","No PageValues + PageValues.","Diagnostic upper-feature scenario; possible timing/target-dependence concerns."]],[131,205,159])
p("Month is excluded from all predictors because it defines the held-out groups. Preprocessing is fitted only on training records: log(1+x) then standardization for counts and durations, standardization for other continuous variables, one-hot encoding of categorical identifiers with unseen categories ignored. All pipelines have fixed hyperparameters before fitting.")
p("The UCI description connects PageValues to pages associated with transactions, and the other rates to aggregate analytics. Their computation windows are not fully documented. We therefore do not assert confirmed target leakage; the ablation is a sensitivity analysis of uncertain feature availability. Even conservative aggregates may describe a completed session, rather than an early-session decision point.","Small2")
page()
h("2. Models and evaluation")
p("<b>Logistic regression:</b> L2-regularized logit with C=1 (probability model, interpretable benchmark). <b>Random forest:</b> 220 trees, minimum leaf size 12, sqrt feature sampling. <b>Histogram gradient boosting:</b> 150 iterations, learning rate .07, maximum 15 leaves, L2=1. Model selection uses maximum validation average precision within the conservative feature set (tie-break lower Brier). No post-holdout model reselection. A constant training-prevalence forecast provides a baseline.")
p("ROC AUC evaluates pairwise ordering; average precision (AP) summarizes precision-recall ranking under class imbalance. Brier score is mean squared probability error; log loss penalizes miscalibrated confident predictions. Expected calibration error (ECE) uses ten fixed-width bins. F1 uses the threshold maximizing F1 on validation, then fixed on holdout. Metrics are descriptive for this sample.")
h("Held-out comparison")
d=metrics[metrics.scope.eq("test")]
table(["Features / algorithm","AUC","AP","Brier","F1"],[[labels[x.feature_set]+" / "+short[x.model],f(x.roc_auc),f(x.average_precision),f(x.brier),f(x.f1)] for x in d.itertuples()],[259,59,59,59,59])
img("feature_ablation.png",width=456)
p("Figure 2. Out-of-sample average precision by feature specification and model. Dashed line: holdout conversion prevalence. Logistic regression performs better than the preselected random forest within conservative features in this particular test; this is a reported observation, not a reason to reselect using the holdout.","Caption2")
page()
h("3. Probability reliability and capacity")
img("precision_calibration.png",width=470)
p("Figure 3. Held-out precision-recall and reliability diagrams for the validation-selected random forest. AUC/AP measure ranking, while the reliability plot compares mean forecast probability with observed outcome fraction in occupied bins. Full-analytics features improve discrimination but do not guarantee calibration.","Caption2")
p("Training conversion prevalence is 10.6%, validation 18.4%, and holdout 20.7%. The change in observed prior probability is one reason that forecast calibration deserves explicit evaluation. The selected conservative random forest's Brier score is 0.160 versus training-prevalence baseline 0.174, while ECE is 0.071. No recalibration on holdout is allowed.")
h("Paired bootstrap uncertainty")
table(["Full minus conservative (RF)","Estimate","95% interval"],[[x.metric.replace("_"," "),f(x.point),f"[{x.lower:.3f}, {x.upper:.3f}]"] for x in boot.itertuples()],[250,86,159])
p("Intervals: 600 paired bootstrap draws resampling sessions within each holdout month, with the same bootstrap indices for both feature sets. These are conditional on the fitted models and the observed months; training estimation and future temporal uncertainty are not captured. This is not a causal contrast.")
h("Top 10% retrospective ranking")
c=cap[(cap.model==sel)&(cap.fraction==.10)]
table(["Feature specification","Conversions","Capture","Lift vs prevalence"],[[labels[x.feature_set],f"{x.conversions}/{x.k}",pct(x.capture),f"{x.lift:.2f}x"] for x in c.itertuples()],[183,110,92,110])
p("The top 10% conservative ranking identifies 171 of 1,091 held-out conversions among 528 selected sessions. Observed lift compares selected-session conversion prevalence against the overall holdout; it is not incremental sales from a marketing intervention. Ties are broken by original row order; the ranking uses forecast probabilities only.","Small2")
page()
h("4. Interpretation and application")
img("capacity_capture.png",width=385)
p("Figure 4. Capture vs fraction of sessions selected. The diagonal represents an uninformative random ordering in expectation. This curve is a descriptive ranking diagnostic, not a campaign-profit estimate.","Caption2")
p("The conservative feature set retains modest ranking power; adding PageValues and page-level analytics greatly increases performance in this observed sample. Permutation importance for the conservative forest suggests VisitorType and ProductRelated_Duration are important predictive signals (holdout AP decreases approximately .039 and .028 after permutation). These are associations, not causes. A practical business analytics workflow should verify which features exist at a precisely defined decision time, train on earlier observations, validate on new periods, and monitor calibration and ranking quality.")
h("5. Limitations and future work")
p("The dataset lacks event timestamps, true early-session snapshots, campaign allocation, conversion value and intervention outcomes. The month split assumes a calendar ordering within the single-year collection; no precise session chronology is established. Changes across months may reflect a mix of visitor composition, promotions and other unobserved factors. Duplicate complete vectors can be distinct sessions; the UCI description supports retaining them but does not certify identity. The bootstrap omits training-set variability and cross-period uncertainty. Tested hyperparameters are fixed illustrative choices and only one dataset is studied. A live deployment would need temporally available features, an untouched later cohort, prospective validation, calibrated monitoring and a randomized intervention test if causal uplift is the goal.")
h("Conclusion")
p("The central finding is a trade-off between measured predictive performance and the credibility of feature availability. Feature sensitivity, validation discipline, probability scoring and conditional uncertainty give a more informative evaluation than accuracy alone. Results are an independent reproducible working paper, not a claim of global novelty or peer-reviewed publication.")
h("References")
p("Sakar, C. &amp; Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q (CC BY 4.0).","Small2")
p("Sakar, C. O., Polat, S. O., Katircioglu, M., &amp; Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. Neural Computing and Applications, 31, 6893-6908.","Small2")
p("Reproducibility: the accompanying Python code, source CSV with attribution, metadata, aggregate tables, dashboard and seven unit tests remake this analysis. AI-assisted analysis should be independently reviewed and disclosed in accordance with academic requirements.","Small2")
def footer(canvas,doc):
 canvas.saveState();canvas.setStrokeColor(line);canvas.line(50,42,A4[0]-50,42);canvas.setFont("Helvetica",8);canvas.setFillColor(muted);canvas.drawString(50,28,"Independent applied statistics working paper | YENELUNE");canvas.drawRightString(A4[0]-50,28,str(doc.page));canvas.restoreState()
out=root/"docs"/"research_report.pdf"
doc=SimpleDocTemplate(str(out),pagesize=A4,rightMargin=50,leftMargin=50,topMargin=46,bottomMargin=56,title="Predicting E-commerce Conversion Under Temporal Shift",author="Independent YENELUNE research draft")
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(out)
