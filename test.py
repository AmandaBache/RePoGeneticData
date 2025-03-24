import numpy as np
import pymc as pm
import aesara.tensor as at
import arviz as az
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pa


import warnings
warnings.filterwarnings('ignore')

#data for allele pairs of different ethnicities 
#manual data 
snp_data = np.array([[0.476297, 0.095492, 0.428211],
                        [0.512438, 0.084577, 0.402985],
                        [0.513035, 0.078794, 0.408171],
                        [0.154781, 0.383306, 0.461912],
                        [0.120743, 0.417957, 0.4613],
                        [0.449735, 0.098765, 0.451499],
                        [0.39761, 0.143651, 0.458739],
                        [0.366246, 0.162266, 0.471489]])


#to automate data, keeps relevant rows 
dataFile = pa.read_csv("dataTest.csv", usecols= [0,5,6,7])
# remove rows with composite ethnicities 
dataFile = dataFile[~dataFile.iloc[:,0].isin(["Asian", "Other", "African"])]
#only keep composite + latin american 
dataFile_composite = dataFile[dataFile.iloc[:,0].isin(["Asian", "European", "African", "Latin American 1", "Latin American 1"])]

snp_data_csv = dataFile.iloc[:,1:].to_numpy()
snp_data_composite = dataFile_composite.iloc[:,1:].to_numpy()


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
                     "east asian", "other asian", "latin american afro-caribbean",
                     "latin american european", "south asian"]

#allele pairs
AA=0 #1.9 risk 
AG=1 #slightly increased risk 
GG=2 #normal risk 

## allele pair names
allele_pairs = ["AA", "AG", "GG"]







with pm.Model() as genomics:
    snp_data_tensor = at.as_tensor_variable(snp_data_csv)

    N = 1
    ethnicity = [pm.Categorical('ethnicity'+str(i),p=[0.125]*8) for i in range(N)]
    
    #find probability of alleles based on ethnicity
    def rs39_alleleprobs(ethnicity):
        return snp_data_tensor[ethnicity]

    
    #genotype to phenotype
    def rs39_pheno(genotype):
        return at.any(at.eq(genotype, AA) | at.eq(genotype, AG)).astype("int32") 
    
    rs39_genotype = [pm.Deterministic('rs39_genotype'+str(i), pm.Categorical('rs39_allelepair'+str(i), p = rs39_alleleprobs(ethnicity[i]))) for i in range(N)]
    
    rs39_phenotype = [pm.Deterministic('rs39_phenotype'+str(i), rs39_pheno(rs39_genotype[i])) for i in range(N)] # 1: higher risk of RLS, 0: normal risk of RLS

    obs = pm.DiracDelta("obs", rs39_phenotype, observed = [1]);
  
with genomics:
    trace = pm.sample(cores=1);
pm.plot_posterior(trace, var_names = ["ethnicity0"])
trace = az.from_netcdf('trace.netcdf')

# Non-zero values for RLS in rs39
rs39_nonzero = [AA, AG]
# Create figure
fig, ax = plt.subplots(1, 1, figsize=(5, 5), constrained_layout=True)

# Compute heatmap data for ethnicity vs genotype probabilities
heatmap_data = [
    [
        np.mean(
            (trace.posterior['ethnicity_0'][:, :].values == j) & 
            (trace.posterior['rs39_genotype0'][:, :].values == i)
        ) 
        for i in rs39_nonzero
    ] 
    for j in range(8)
]

# Generate heatmap
sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="gray_r", ax=ax)

# Set title and axis labels
ax.set_title('$p(E,H^{rs39}_0,H^{rs39}_1)$')

# Define Y-axis labels (Ethnicities)
ax.set_yticklabels([
    'European', 'African Other', 'African American', 'East Asian', 
    'Other Asian', 'Latin American Afro-Caribbean', 
    'Latin American European', 'South Asian'
], rotation=20)

# Define X-axis labels (Genotypes)
ax.set_xticklabels(["AA", "AG"], rotation=20)

# Show the plot
plt.show()