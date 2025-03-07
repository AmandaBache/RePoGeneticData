import numpy as np
import pymc3 as pm

def rs39_dist(ethnicity):
    return snp_data[ethnicity]

def rs39_anon(allelePair):
    return np.array((allelePair == AA or allelePair == AG), dtype=np.int64) # 0: increased risk,  1: moderate risk

N = 1
ethnicity = [pm.Categorical('ethnicity_'+str(i),p=[0.11, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11]) for i in range(0,N)]

rs39_genotype = [pm.Determistic('rs39_genotype_'+str(i), pm.Categorical('rs39_diplotype_'+str(i), p=rs39_dist(ethnicity[i]))) for i in range(0, N)] #Unsure about the exclusion of shape
rs39_phenotype = [pm.Determinsitc('rs39_phenotype_'+str(i), rs39_anon(rs39_genotype[i])) for i in range (0,N)]

    