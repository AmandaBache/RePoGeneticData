import numpy as np
import pymc as pm
import aesara.tensor as at

import warnings
warnings.filterwarnings('ignore')

#data for allele pairs of different ethnicities 
snp_data = np.array([[0.476297, 0.095492, 0.428211],
                        [0.512438, 0.084577, 0.402985],
                        [0.513035, 0.078794, 0.408171],
                        [0.154781, 0.383306, 0.461912],
                        [0.120743, 0.417957, 0.4613],
                        [0.449735, 0.098765, 0.451499],
                        [0.39761, 0.143651, 0.458739],
                        [0.366246, 0.162266, 0.471489]])

#ethnicities 
EUROPEAN = 0
AFRICAN_OTHER = 1
AFRICAN_AMERICAN = 2
ASIAN_EAST = 3
ASIAN_OTHER = 4
LATIN_AMERICAN_AFRICAN = 5
LATIN_AMERICAN_EURO = 6
ASIAN_SOUTH = 7

ETHNICITIES = [ EUROPEAN, AFRICAN_OTHER, AFRICAN_AMERICAN,
                ASIAN_EAST, ASIAN_OTHER, LATIN_AMERICAN_AFRICAN,
                LATIN_AMERICAN_EURO, ASIAN_SOUTH]
ETHNICITIES_NAMES = ["european", "african other", "african american",
                     "east asian", "other asian", "latin american afro-caribbean"
                     "latin american european", "south asian"]

#allele pairs
AA=0 #1.9 risk 
AG=1 #slightly increased risk 
GG=2 #normal risk 

## allele pair names
allele_pairs = ["AA", "AG", "GG"]

with pm.Model() as genomics:
    snp_data_tensor = at.as_tensor_variable(snp_data)

    N = 1
    ethnicity = ethnicity = [pm.Categorical('ethnicity_'+str(i),p=[0.125]*8) for i in range(N)]
    
    #find probability of alleles based on ethnicity
    def rs39_alleleprobs(ethnicity):
        return snp_data_tensor[ethnicity]

    #genotype to phenotype
    def rs39_pheno(genotype):
        return np.isin(genotype.eval(), [AA, AG]).astype(int)
    
    rs39_genotype = [pm.Deterministic('rs39_genotype'+str(i), pm.Categorical('rs39_allelepair'+str(i), p = rs39_alleleprobs(ethnicity[i]))) for i in range(N)]
    rs39_phenotype = [pm.Deterministic('rs39_phenotype'+str(i), rs39_alleleprobs(rs39_genotype[i])) for i in range(N)] #should output 0 or 1, based on it they have the AA/AG or GG allele pair.

    print("Phenotype (Raw Tensor):", rs39_phenotype)  # PyMC Tensor
    print("Phenotype (Evaluated):", rs39_phenotype[0].eval()) #outputs the probability array when it is meant to output 0 or 1. 