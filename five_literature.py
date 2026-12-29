"""Separate published protocols; these numbers are not local reproductions."""
from five_protocol import *
SP='https://arxiv.org/pdf/2508.06429#page=14'
PROTO='https://www.ijcaonline.org/archives/volume187/number36/chowdhury-2025-ijca-925622.pdf#page=6'
KAN='https://arxiv.org/pdf/2612.22116#page=4'
LARGE=[
 ('MedMamba-B','表 6',96.40,98.30,'https://arxiv.org/html/2403.03849v5','常规训练划分，列出 89,996 / 11,959 张训练图'),
 ('MedViTV2-L','表 4',97.70,98.70,'https://arxiv.org/pdf/2502.13693','常规训练划分，列出 89,996 / 11,959 张训练图'),
 ('MedLiT-seed','表 1',95.32,98.60,'https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1824634/full#T1','训练集微调，验证集选模型'),
 ('MO-MAE','表 3',95.30,98.80,'https://arxiv.org/pdf/2605.26287#page=7','报告预训练与微调，没有给出相同的每类标注上限'),
 ('HamCls','表 3',96.65,98.85,'https://arxiv.org/pdf/2603.21377#page=16','使用官方划分，输入 224 像素')]
FEWM=['SPARSE','SPARSE 集成','SGAN','MatchGAN','CISSL','SEC-GAN','TripleGAN','ECGAN']
FEW={
 (P,5):[75.1,77.8,10.0,18.7,36.7,45.3,67.6,18.6],
 (B,5):[86.8,88.7,17.3,30.2,46.3,81.3,86.2,24.1],
 (P,10):[83.5,87.3,9.9,37.2,33.2,65.7,79.2,5.0],
 (B,10):[89.5,90.7,17.1,40.7,50.5,85.1,89.0,26.6],
 (P,20):[89.4,90.9,9.5,33.5,43.9,64.9,80.1,8.4],
 (B,20):[92.5,93.9,17.3,64.9,55.6,91.3,91.7,31.1]}
def export():
    save(OUT/'few_shot_references.csv',[dict(dataset=d,shot=k,method=m,per_class_score=FEW[d,k][i],source=SP,origin='SPARSE paper' if i<2 else 'Re-evaluated by SPARSE authors') for d,k in FEW for i,m in enumerate(FEWM)])
    save(OUT/'standard_references.csv',[dict(method=m,table=t,path_acc=p,blood_acc=b,source=u,protocol=a) for m,t,p,b,u,a in LARGE])
if __name__=='__main__':export()
