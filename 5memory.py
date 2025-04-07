import numpy as np
import pymc as pm
import aesara.tensor as at
import arviz as az
import seaborn as sns
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings('ignore')

#data for allele pairs of different ethnicities 
snp_data = np.array([[0.456917, 0.105452, 0.43763],    # European
                        [0.181974, 0.335846, 0.48218],    # African
                        [0.031873, 0.653386, 0.314741],   # Asian
                        [0.392885, 0.152174, 0.454941],   # Other
                    ])
                        

# SNP rows for Latin American 1 and 2
la1 = np.array([0.293801, 0.177898, 0.528302])
la2 = np.array([0.162283, 0.380526, 0.457191])

# Sample sizes
n1 = 742
n2 = 7148

# Weighted average
latin_american_combined = (la1 * n1 + la2 * n2) / (n1 + n2)

new_snp_data = np.insert(snp_data, 3, latin_american_combined, axis=0)  # insert merged row

#ethnicities 
EUROPEAN = 0
AFRICAN = 1
ASIAN = 2
LATIN_AMERICAN = 3
OTHER = 4


ETHNICITIES = [EUROPEAN, AFRICAN, ASIAN, LATIN_AMERICAN, OTHER]
ETHNICITIES_NAMES = ["european", "african", "asian", "latin american", "other"]

#allele pairs
CC=0 #bad 
TT=1 #good
CT=2 #good

## allele pair names
allele_pairs = ["CC", "TT", "CT"]

with pm.Model() as genomics:
    snp_data_tensor = at.as_tensor_variable(new_snp_data)

    N = 1
    ethnicity = [pm.Categorical('ethnicity'+str(i),p=[0.2]*5) for i in range(N)]
    
    #find probability of alleles based on ethnicity
    def rs39_alleleprobs(ethnicity):
        return snp_data_tensor[ethnicity]
    
    #genotype to phenotype
    def rs39_pheno(genotype):
        return at.any(at.eq(genotype, CT) | at.eq(genotype, TT)).astype("int32") # 1: good, 0: bad
    
    rs39_genotype = [pm.Deterministic('rs39_genotype'+str(i), pm.Categorical('rs39_allelepair'+str(i), p = rs39_alleleprobs(ethnicity[i]))) for i in range(N)]
    
    rs39_phenotype = [pm.Deterministic('rs39_phenotype'+str(i), rs39_pheno(rs39_genotype[i])) for i in range(N)] # 1: Taster 0: Non taster

    #obs = pm.DiracDelta("obs", rs39_phenotype, observed = [1])
  
with genomics:
    trace = pm.sample(cores=1)
    
pm.plot_posterior(trace, var_names = ["ethnicity0"])

# print(trace.posterior.variables)

# trace = az.from_netcdf('trace.netcdf')

# Create figure
fig, ax = plt.subplots(1, 1, figsize=(5, 5), constrained_layout=True)

# Compute heatmap data for ethnicity vs genotype probabilities
heatmap_data = np.zeros((5, 2))

# Flatten arrays for easier indexing
ethnicity_values = trace.posterior['ethnicity0'].values.flatten()
genotype_values = trace.posterior['rs39_genotype0'].values.flatten()

for eth in range(5):
    good = (ethnicity_values == eth) & ((genotype_values == CT)| (genotype_values == TT))
    heatmap_data[eth, 0] = np.mean(good)

    bad = (ethnicity_values == eth) & ((genotype_values == CC))
    heatmap_data[eth, 1] = np.mean(bad)

# Generate heatmap
sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="gray_r", ax=ax)

# Set title and axis labels
ax.set_title('Rs17070145')

# Define Y-axis labels (Ethnicities)
ax.set_yticklabels(['European', 'African', 'Asian', "Latin American", 'Other'], rotation=20)

# Define X-axis labels (Genotypes)
ax.set_xticklabels(["Good Retention", "Bad Retention"], rotation=20)

# Show the plot
plt.show()