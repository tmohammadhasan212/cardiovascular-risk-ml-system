"""Scientific subgroup-uncertainty and information-availability figures."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.fairness_review import REPORTS as FAIR_REPORTS
from src.models.diagnostic_feature_review import REPORTS as DIAG_REPORTS

DESIGNS={'stratified_split':'Source mixture','held_out_site':'Excluded source center'}


def plot():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    table=pd.read_csv(FAIR_REPORTS/'group_metrics.csv')
    cells=[('sex','0','Sex code 0'),('sex','1','Sex code 1'),('age_band','under_50','Age <50'),
           ('age_band','50_to_59','Age 50–59'),('age_band','60_plus','Age 60+')]
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharey=True)
    for col,(scheme,title) in enumerate(DESIGNS.items()):
        for row,metric in enumerate(['recall','specificity']):
            ax=axes[row,col]
            for offset,stage,label,color in [(-.08,'fixed/raw','Fixed incumbent specification','#0072b2'),
                                              (.08,'selected/raw','Seven-family selection procedure','#d55e00')]:
                points=[];lows=[];highs=[]
                for dimension,group,_ in cells:
                    item=table[(table.scheme==scheme)&(table.stage==stage)&(table.dimension==dimension)&(table.group==group)&(table.metric==metric)].iloc[0]
                    points.append(item.estimate);lows.append(item.conditional_low);highs.append(item.conditional_high)
                points=np.asarray(points)
                ax.errorbar(np.arange(5)+offset,points,yerr=[points-np.array(lows),np.array(highs)-points],
                            fmt='o',capsize=3,color=color,label=label)
            ax.set_xticks(np.arange(5),[c[2].replace(' ','\n',1) for c in cells])
            ax.set(ylim=(0,1.03),ylabel=metric.capitalize(),title=title if row==0 else '')
            ax.grid(axis='y',alpha=.2)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.07))
    fig.suptitle('Demographic performance: observed source-case disparities',fontsize=15)
    fig.text(.5,.015,'Bands: pointwise conditional case-resampling percentiles; observed site/target/sex/age-cell counts fixed.\nNot refit/new-center confidence bounds or fairness certification. Sparse intersections and denominators are in the tables.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.13,1,.94));fig.savefig(FAIR_REPORTS/'group_performance.png',dpi=180);plt.close(fig)

    summary=pd.read_csv(DIAG_REPORTS/'summary.csv')
    tiers=['basic_6','resting_ecg_7','exercise_11','full_13'];labels=['Basic 6','+ Rest ECG 7','+ Exercise 11','Full 13']
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for col,(scheme,title) in enumerate(DESIGNS.items()):
        data=summary[summary.scheme==scheme].set_index('stage')
        for row,metric in enumerate(['balanced_accuracy','roc_auc']):
            ax=axes[row,col]
            for track,label,color in [('selected','Retuned seven-family procedure','#0072b2'),('fixed','Fixed AdaBoost','#d55e00')]:
                ax.plot(range(4),[data.loc[f'{track}/{t}',metric] for t in tiers],marker='o',label=label,color=color)
            ax.set_xticks(range(4),labels);ax.set_ylabel('Mean outer balanced accuracy' if row==0 else 'Mean outer ROC-AUC');ax.grid(axis='y',alpha=.2)
        axes[0,col].set_title(title)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.06))
    fig.suptitle('Information-availability tiers: same cases, paired outer folds',fontsize=15)
    fig.text(.5,.015,'No complete-case deletion; full-13 baseline reused and replayed. Native decisions; no calibration or threshold tuning.\nHistorical diagnostic-label classification, not validated screening or evidence of measurement timing.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.13,1,.94));fig.savefig(DIAG_REPORTS/'comparison.png',dpi=180);plt.close(fig)

    availability=pd.read_csv(DIAG_REPORTS/'input_availability.csv');sites=sorted(availability.site.unique())
    matrix=np.array([[100*availability[(availability.site==s)&(availability.tier==t)].iloc[0].complete_records/
                       availability[(availability.site==s)&(availability.tier==t)].iloc[0].records for t in tiers] for s in sites])
    fig,ax=plt.subplots(figsize=(10,5));im=ax.imshow(matrix,vmin=0,vmax=100,cmap='Blues')
    for i in range(4):
        for j in range(4):ax.text(j,i,f'{matrix[i,j]:.1f}%',ha='center',va='center',color='white' if matrix[i,j]>55 else '#222222')
    ax.set_xticks(range(4),['Basic\n6','Rest ECG\n7','Exercise\n11','Full\n13']);ax.set_yticks(range(4),sites)
    ax.set_title('Observed complete-input fraction by source center')
    fig.colorbar(im,ax=ax,label='Complete records (%)')
    fig.text(.5,.02,'All source cases remain in evaluation; missing measurements are imputed using training-only fits.\nCompleteness is a data-quality description, not evidence of pre-test collection or clinical feasibility.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.1,1,.96));fig.savefig(DIAG_REPORTS/'input_availability.png',dpi=180);plt.close(fig)


def write_report_tables():
    import json
    groups=pd.read_csv(FAIR_REPORTS/'group_metrics.csv')
    lines=['# Demographic assessment — source-only recorded-label predictions','',
           'No fairness certification or demographic decision changes. Intervals in group_metrics.csv are conditional fixed-prediction percentiles, not refit/new-center confidence bounds. Empty/sparse intersections remain in the CSVs.','',
           '| Design | Stage | Group | n | Positive labels | Negative labels | Recall | Specificity | AUC |',
           '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    fmt=lambda v:f'{v:.4f}' if pd.notna(v) else 'NA'
    for (scheme,stage,dimension,group),sub in groups[groups.dimension.isin(['sex','age_band'])].groupby(['scheme','stage','dimension','group'],sort=True):
        values=sub.set_index('metric');row=values.iloc[0]
        lines.append(f"| {scheme} | {stage} | {dimension}:{group} | {int(row.records)} | {int(row.positives)} | {int(row.negatives)} | {fmt(values.loc['recall','estimate'])} | {fmt(values.loc['specificity','estimate'])} | {fmt(values.loc['roc_auc','estimate'])} |")
    lines+=['','Complete counts, uncertainty and 84 predeclared disparity summaries accompany the scientific review. Prediction rows repeatedly describe734 cases, not new patients.']
    (FAIR_REPORTS/'report.md').write_text('\n'.join(lines)+'\n')
    summary=pd.read_csv(DIAG_REPORTS/'summary.csv')
    decision=json.loads((DIAG_REPORTS/'decision.json').read_text())
    lines=['# Diagnostic-input availability — paired nested comparison','',
           f"Basic6 descriptive candidacy gate: **{'passed' if decision['passed'] else 'failed'}**. No screening validation or active-model replacement.",'',
           '| Design | Stage | Accuracy | Balanced accuracy | Recall | Specificity | AUC |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in summary.to_dict('records'):
        lines.append(f"| {row['scheme']} | {row['stage']} | {row['accuracy']:.4f} | {row['balanced_accuracy']:.4f} | {row['recall']:.4f} | {row['specificity']:.4f} | {row['roc_auc']:.4f} |")
    lines+=['','All tiers share the same cases/folds. Full13 is reused from the pinned parent; no outer-table tier winner is promoted. Imputation, missingness, historical research reuse and measurement chronology limit claims.']
    (DIAG_REPORTS/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    plot()
    write_report_tables()
