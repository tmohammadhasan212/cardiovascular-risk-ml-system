"""Plot saved feature-representation comparisons and dependent fold contrasts."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.feature_engineering_review import REPORTS, load_protocol

LABELS = ['Raw 13','All four','No HR\nratio','No BP x\nchol','No exang x\nST','No age\nflag']
DESIGNS = {'stratified_split':'Source mixture (5 outer folds)',
           'held_out_site':'Excluded center (4 outer folds)'}


def plot(reports=REPORTS):
    plan=load_protocol()
    summary=pd.read_csv(reports/'summary.csv')
    contrasts=pd.read_csv(reports/'paired_contrasts.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    positions=np.arange(6)
    for column,(scheme,title) in enumerate(DESIGNS.items()):
        values=summary[summary.scheme==scheme].set_index('stage')
        for row,metric in enumerate(['balanced_accuracy','roc_auc']):
            ax=axes[row,column]
            for track,label,color in [('selected','Retuned seven-family procedure','#0072b2'),
                                      ('fixed','Fixed incumbent AdaBoost','#d55e00')]:
                scores=[values.loc[f'{track}/{v}',metric] for v in plan['variant_order']]
                ax.plot(positions,scores,marker='o',color=color,label=label)
            ax.scatter([6],[values.loc['joint_selected',metric]],marker='D',s=55,
                       color='#009e73',label='Inner-selected feature + model procedure',zorder=5)
            ax.set_xticks(np.arange(7),LABELS+['Joint\nchoice'])
            ax.set_ylabel('Mean outer balanced accuracy' if row==0 else 'Mean outer ROC-AUC')
            ax.grid(axis='y',alpha=.2)
        axes[0,column].set_title(title)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.05))
    fig.suptitle('Original versus engineered representations: source-only nested evaluation',fontsize=14)
    fig.text(.5,.012,'Joint choice uses inner data only; no outer-table model promotion. Means are conditional historical estimates, not clinical validation.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.11,1,.94))
    fig.savefig(reports/'comparison.png',dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(13,8),sharey=True)
    variants=[v for v in plan['variant_order'] if v!='all_engineered']
    xlabels=['All vs\nraw','All vs no\nHR ratio','All vs no\nBP x chol','All vs no\nexang x ST','All vs no\nage flag']
    for column,(scheme,title) in enumerate(DESIGNS.items()):
        for row,track in enumerate(['selected','fixed']):
            ax=axes[row,column]
            sub=contrasts[(contrasts.scheme==scheme)&(contrasts.track==track)]
            for i,variant in enumerate(variants):
                values=sub[sub.contrast==f'all_engineered_minus_{variant}'].balanced_accuracy.to_numpy()*100
                offsets=np.linspace(-.12,.12,len(values))
                ax.scatter(i+offsets,values,color='#0072b2',alpha=.55,s=30)
                ax.scatter(i,values.mean(),color='#222222',marker='D',s=42,zorder=4)
            ax.axhline(0,color='#777777',linewidth=1)
            ax.set_xticks(range(len(variants)),xlabels)
            ax.set_title(title+' — '+('retuned' if track=='selected' else 'fixed AdaBoost'))
            ax.set_ylabel('Balanced accuracy difference (pp)')
            ax.grid(axis='y',alpha=.2)
    fig.suptitle('Preplanned paired feature-ablation contrasts',fontsize=15)
    fig.text(.5,.02,'Blue: individual dependent outer-fold differences. Black diamonds: their unweighted mean.\nNo confidence intervals or causal feature-effect claims; retuned contrasts also include family/parameter changes.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.94))
    fig.savefig(reports/'ablations.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    plot()
