"""Generate the English tables from the same CSVs as the talk."""
from five_tables import *
DIR=ROOT/'paper'
EN=['HOG + SVM','LBP + SVM','GLCM + SVM','Joint SVM','Scratch CNN','ResNet18 probe','ResNet18 fine-tune','General ridge','Specialist ridge','Fused ridge','General prototype','Specialist prototype','Fused prototype','Uniform weights','Adaptive agent']
def line(*cols):return ' & '.join(str(x) for x in cols)+r' \\'+'\n'
def begin(cols,wide=False):
    return '\\begin{table'+('*' if wide else '')+'}[t]\n'+r'\centering\small\setlength{\tabcolsep}{'+('8pt' if wide else '4pt')+r'}\begin{tabular}{'+cols+'}\n\\toprule\n'
def end(caption,key,wide=False):
    return r'\bottomrule\end{tabular}'+'\n'+r'\caption{'+caption+'}\\label{tab:'+key+'}\n\\end{table'+('*' if wide else '')+'}\n'
def bm(d,k,m,field='ba'):return val(d,k,m,field)
def task(d):return 'Tissue' if d==P else 'Blood'
def table1():
    out=begin('lrrrrrr',True)
    out+=r'& \multicolumn{3}{c}{PathMNIST} & \multicolumn{3}{c}{BloodMNIST}\\'+'\n'
    out+=line('Method','5','10','20','5','10','20')+r'\midrule'+'\n'
    for m,n in zip(ALL,EN):
        if m in [DEEP[0],DEEP[1],EXPERTS[0],'uniform']:out+=r'\midrule'+'\n'
        out+=line(n,*[bm(d,k,m) for d,k in SC])
    return out+end(r'Mean balanced accuracy (\%) for 10 matched draws per column. The header gives the labeled images per class. All methods share the same draw. The final two rows operate on exactly the same six fitted classifiers.','main',True)
def table2():
    out=begin('lrrr')
    out+=line('Task','vs. uniform','95\\% interval','vs. fused')+r'\midrule'+'\n'
    for d,k in SC:
        out+=line(task(d)+' '+str(k),dv(d,k),ci(d,k),dv(d,k,'fusion_ridge'))
    return out+end('Adaptive minus fixed controls in percentage points. Intervals refer to the paired comparison with uniform weights. The fused control fits a single ridge classifier.','diff')
def table3():
    out=begin('lrrrr')
    out+=line('Task','Epoch','Train','Test','Gap')+r'\midrule'+'\n'
    for d in CL:
        for j,e in enumerate((1,10,30,60)):
            out+=line(task(d) if j==0 else '',e,*[f'{avg_curve(d,5,e,f):.2f}' for f in ('train','test','gap')])
    return out+end(r'Scratch CNN with five labeled images per class. The gap is mean training ACC minus mean test ACC in points. Test scores were computed after the training schedule was complete.','gap')
def table4():
    out=begin('lrrrrrr',True)
    out+=r'& \multicolumn{3}{c}{PathMNIST} & \multicolumn{3}{c}{BloodMNIST}\\'+'\n'
    out+=line('System','5','10','20','5','10','20')+r'\midrule'+'\n'
    for j,m in enumerate(FEWM):out+=line('SPARSE ensemble' if j==1 else m,*[f'{FEW[d,k][j]:.1f}' for d,k in SC])
    out+=r'\midrule'+'\n'+line('Adaptive agent',*[val(d,k) for d,k in SC])
    return out+end(r'Scores by labels per class (\%). The first eight rows reproduce the per-class results reported by the SPARSE authors in their appendix~\cite{sparse}, including six methods evaluated by those authors. Our row reports BA on new fits.','few',True)
def table5():
    out=begin('lrr')
    out+=line('Published setting','Tissue','Blood')+r'\midrule'+'\n'
    for (name,t,p,b,*_),cite in zip(LARGE,['medmamba','medvitv2','mlseed','momae','hamcls']):out+=line(name+r'~\cite{'+cite+'}',f'{p:.2f}',f'{b:.2f}')
    out+=r'\midrule'+'\n'+line('Ours, 20 per class',val(P,20,'agent','acc'),val(B,20,'agent','acc'))
    return out+end(r'Test ACC (\%) under different resource assumptions. Published results are from the original papers and have no matched five-, ten- or twenty-shot constraint.','standard')


def build():
    meta=r"""\newcommand{\abstractresults}{At five labels per class, adaptive weighting reaches 93.95\% balanced accuracy on tissue and 92.05\% on blood. Its gains over uniform aggregation are 0.66 and 1.08 percentage points, respectively. Against a single specialist ridge classifier the corresponding differences are $+0.06$ and $-0.53$ points.}
\newcommand{\finalresults}{Under fixed downstream supervision, replacing general with specialist features produced the largest gain among the controlled changes. A cross-fitted agent improved on a uniform mixture in all six settings, while a single specialist ridge classifier remained competitive and was particularly effective on blood cells.}
"""
    (DIR/'five_values.tex').write_text(meta,encoding='utf8')
    text=table1()+table3()+r"""
\subsection{Handcrafted features and sample efficiency}
Table~\ref{tab:main} reports the full set of models. With five labels per class, the joint SVM obtains 47.09\% BA on tissue and 45.51\% on blood. On blood the co-occurrence descriptor alone reaches 48.98\%. Concatenating all feature families therefore costs 3.48 points compared with the single descriptor on this task. At twenty tissue labels per class, LBP alone also exceeds the combined SVM. Extra dimensions can be costly when only a few examples define the boundary. The grayscale baselines additionally discard stain and color information.

\subsection{Generalization of the scratch CNN}
The network reaches 100\% training accuracy on both five-shot tasks at epoch 60 (Table~\ref{tab:gap}). Mean test accuracy reaches only 50.12\% on tissue and 63.52\% on blood. Both test curves continue upward after epoch 30 even though training accuracy is already near saturation. These observations indicate a substantial generalization gap. They do not show a downturn in test accuracy or imply that stopping at epoch 30 would have performed better. The blood CNN also improves from 63.71\% to 80.53\% BA when the quota rises from five to twenty.

\subsection{Transfer and task-specific features}
Fine-tuning the last residual stage changes five-shot BA relative to the linear probe by $-2.56$ points for tissue and $-0.92$ for blood. At twenty examples per class these differences become $+1.66$ and $+8.06$ points. The two training ranges use the same initialization and optimizer for the head. Our data are consistent with limited labels making additional trainable parameters less useful under this particular schedule.

With the ridge head fixed, replacing general features with specialist features increases five-shot BA by 12.48 points on tissue and 12.59 on blood. Fusion achieves 93.82\% and 92.33\%, slightly below the corresponding specialist-only results. These differences are conditional on the chosen checkpoints. The architectures, upstream data and pretraining objectives are not controlled by this substitution.

"""+table2()+r"""
\subsection{Incremental contribution of the decision agent}
On five-shot tissue classification, the specialist ridge weight moves from 26.0\% for draw 0 to 93.1\% for draw 1. The weights therefore change even when the task, feature extractors and budget stay fixed. This observation alone says little about generalization.

Table~\ref{tab:diff} compares decisions on exactly the same scores. At five shots, the agent improves on uniform weights for eight of ten tissue draws and nine of ten blood draws. The differences have 95\% intervals of $[0.16,1.16]$ and $[0.60,1.57]$ points, respectively. The other four intervals are also positive. Uniform aggregation assigns a third of its weight to the two general-only heads even when they underperform. The agent can reduce that share.

The single-model controls qualify the finding. Compared with fixed fused ridge, five-shot differences are $+0.12$ points on tissue and $-0.28$ on blood. The corresponding intervals are $[-0.13,0.38]$ and $[-0.73,0.17]$. Against specialist ridge alone they are $+0.06$ and $-0.53$ points. The best individual expert by mean BA on blood also exceeds the agent at the two larger budgets. Choosing the best expert after seeing test scores would itself require information unavailable at deployment. Nevertheless, specialist ridge is a simple pre-specified candidate with strong performance. Our experiments establish a benefit over naive averaging without establishing that the additional decision cost is necessary.

\paragraph{Weight exchange across support sets.}
After the primary analysis we examined whether a weight vector works especially well on the draw that produced it. Keeping the six base predictors fixed, we substituted each of the nine weight vectors from the other draws of the same dataset and quota, then averaged their individual BA values. Own minus exchanged weights gave $+0.02$, $+0.03$ and $+0.02$ points on tissue and $-0.14$, $-0.10$ and $-0.03$ points on blood, in increasing quota order. We found little evidence for a consistent advantage of refitting the weights on each particular draw. This diagnostic reuses other labeled sets, which may overlap with the current one, and cannot serve as a cost-matched deployment comparison.

"""+table4()+table5()+r"""
\subsection{Comparison with previously reported few-shot results}
SPARSE~\cite{sparse} retains the native $128\times128$ resolution, uses the remaining training examples as unlabeled data and selects a checkpoint using validation accuracy. We follow its per-class reporting convention by computing mean recall across all classes. The SPARSE ensemble reports 77.8\% for five-shot PathMNIST and 88.7\% for five-shot BloodMNIST. The corresponding differences for our system are 16.15 and 3.35 points (Table~\ref{tab:few}). External pretraining, unlabeled images, validation access, image transformations and support draws differ across studies. These are comparisons with published scores and do not isolate the agent.

The number of candidate classes also matters. A study evaluating tasks constructed from only three held-out cell types may use the same number of labels per class as our setup. Such scores answer a different generalization question from predicting all eight classes on the official test split. We exclude reduced-way episodes from the numerical comparison.

\subsection{Comparison with conventional training protocols}
Table~\ref{tab:standard} changes the metric to ordinary test accuracy. We take the B model from MedMamba Table 6, the large model from MedViTV2 Table 4, the seed model from MedLiT Table 1 and the respective systems from Table 3 in MO-MAE and HamVision. MedMamba and MedViTV2 describe splits with 89,996 tissue and 11,959 blood training images. MedLiT fine-tunes on the training split and uses validation checkpoint selection. HamCls uses the official splits at 224 pixels. MO-MAE reports pretraining and fine-tuning without a matched per-class quota.

With twenty labeled examples per class, our test accuracy is 96.70\% for tissue and 96.93\% for blood. These values trail the largest numbers in the table by about 1.00 and 1.92 points. Differences in scale and supervision preclude a matched-resource state-of-the-art claim.

\paragraph{Reproducibility.}
The archive records training indices, initialization seeds, out-of-fold scores, class decisions and paired contrasts. We checked the 300 validation folds, refitted all 60 sets of decision weights from stored scores, verified changes in the last residual stage for all 60 fine-tuned fits and recomputed 2,700 metric values against the original test labels. During reproducibility checks we replaced a duplicate run for tissue seed 4 at five shots with a six-thread CPU fit to match the other scratch CNN runs. This changed only the corresponding mean CNN row (47.15 to 47.23 BA), leaving all agent contrasts unchanged.
"""
    (DIR/'five_experiments.tex').write_text(text,encoding='utf8')
if __name__=='__main__':build()
