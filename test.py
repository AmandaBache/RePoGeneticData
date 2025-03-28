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

ethnicities_amount = 5;
#to automate data, keeps relevant rows 


if (ethnicities_amount == 8):
    dataFile = pa.read_csv("dataTest.csv", usecols= [0,5,6,7])
    # remove rows with composite ethnicities 
    dataFile = dataFile[~dataFile.iloc[:,0].isin(["Asian", "Other", "African"])]

    #remove row labels 
    dataFile = dataFile.drop(dataFile.columns[0], axis= 1)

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


if(ethnicities_amount == 5):
    dataFile = pa.read_csv("dataTest.csv", usecols= [0,2,5,6,7])
    #only keep composite + latin american 
    dataFile = dataFile[dataFile.iloc[:,0].isin(["Asian", "European", "African", "Latin American 1", "Latin American 2", "Other"])]

    la1 = dataFile.iloc[3,2:].to_numpy(dtype=float)
    la2 = dataFile.iloc[4,2:].to_numpy(dtype=float)



    # Sample sizes
    n1 = dataFile.iat[3,1]
    n2 = dataFile.iat[4,1]

    # Weighted average
    latin_american_combined = (la1 * n1 + la2 * n2) / (n1 + n2)

    #remove both latin american rows 
    dataFile = dataFile.drop(index = [7,8]).reset_index(drop=True)
    #remove row labels 
    dataFile = dataFile.drop(dataFile.columns[[0,1]], axis= 1)
    #add combined latin american row 
    dataFile.loc[len(dataFile)] = latin_american_combined

    #ethnicities 
    EUROPEAN = 0
    AFRICAN = 1
    ASIAN = 2
    OTHER = 3
    LATIN_AMERICAN = 4


    ETHNICITIES = [EUROPEAN, AFRICAN, ASIAN, OTHER, LATIN_AMERICAN]
    ETHNICITIES_NAMES = ["european", "african", "asian", "other", "latin american"]

snp_data_csv = dataFile.to_numpy()

#allele pairs
AA=0 #1.9 risk 
AG=1 #slightly increased risk 
GG=2 #normal risk 

## allele pair names
allele_pairs = ["AA", "AG", "GG"]

with pm.Model() as genomics:
    snp_data_tensor = at.as_tensor_variable(snp_data_csv)

    N = 1
    if(ethnicities_amount == 8):
        p= [0.125]*8
    else : p=[0.2]*5
    
    ethnicity = [pm.Categorical('ethnicity'+str(i),p=p) for i in range(N)]
    
    #find probability of alleles based on ethnicity
    def alleleprobs(ethnicity):
        return snp_data_tensor[ethnicity]

    
    #genotype to phenotype
    def phenotype(genotype):
        return at.any(at.eq(genotype, AA) | at.eq(genotype, AG)).astype("int32") 
    
    geno = [pm.Deterministic('genotype'+str(i), pm.Categorical('allelepair'+str(i), p = alleleprobs(ethnicity[i]))) for i in range(N)]
    
    pheno = [pm.Deterministic('phenotype'+str(i), phenotype(geno[i])) for i in range(N)] # 1: higher risk of RLS, 0: normal risk of RLS

    obs = pm.DiracDelta("obs", pheno, observed = [1]);

## sample a new trace
with genomics:
    trace = pm.sample(cores=1)

## save trace in memory
# trace.to_netcdf('trace.netcdf')

## load trace from memory
# trace = az.from_netcdf('trace.netcdf')

print(trace.posterior.keys())
pm.plot_posterior(trace, var_names = ["ethnicity0"])

# # # Create figure
fig, ax = plt.subplots(1, 1, figsize=(5, 5), constrained_layout=True)

# # # Compute heatmap data for ethnicity vs genotype probabilities
heatmap_data = np.zeros((ethnicities_amount, 2))

ethnicity_values = trace.posterior['ethnicity0'].values.flatten()
genotype_values = trace.posterior['genotype0'].values.flatten()


for eth in range(ethnicities_amount):
    # Intolerant: GG
    good = (ethnicity_values == eth) & ((genotype_values == GG))
    heatmap_data[eth, 0] = np.mean(good)

    # Intolerant: AA or AG
    bad = (ethnicity_values == eth) & ((genotype_values == AA) | (genotype_values ==AG))
    heatmap_data[eth, 1] = np.mean(bad)



# Generate heatmap
sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="gray_r", ax=ax)

# Set title and axis labels
ax.set_title('$p(E,H^{rs39}_0,H^{rs39}_1)$')

# Define Y-axis labels (Ethnicities)
ax.set_yticklabels(ETHNICITIES_NAMES, rotation=20)

# Define X-axis labels (Genotypes)
ax.set_xticklabels(["AA", "AG"], rotation=20)

# Show the plot
plt.show()