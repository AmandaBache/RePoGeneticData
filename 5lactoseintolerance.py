import numpy as np
import pymc as pm
import aesara.tensor as at
import arviz as az
import seaborn as sns
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings('ignore')

#data for allele pairs of different ethnicities 
snp_data = np.array([[0.253172, 0.339305, 0.407523],  # European
                        [0.781791, 0.018209, 0.2],       # African
                        [0.985437, 0.0, 0.014563],       # Asian
                        [0.343262, 0.28869, 0.368048]    # Other
                    ])
                        

# SNP rows for Latin American 1 and 2
la1 = np.array([0.452991, 0.153846, 0.393162])
la2 = np.array([0.635375, 0.049407, 0.315217])

# Sample sizes
n1 = 702
n2 = 6072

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
GG=0 #Can taste bitter
AA=1 #Possibly unable to taste bitter in some foods.
AG=2 #Can taste bitter

## allele pair names
allele_pairs = ["GG", "AA", "AG"]

with pm.Model() as genomics:
    snp_data_tensor = at.as_tensor_variable(new_snp_data)

    N = 1
    ethnicity = [pm.Categorical('ethnicity'+str(i),p=[0.2]*5) for i in range(N)]
    
    #find probability of alleles based on ethnicity
    def rs39_alleleprobs(ethnicity):
        return snp_data_tensor[ethnicity]
    
    #genotype to phenotype
    def rs39_pheno(genotype):
        return at.any(at.eq(genotype, GG)).astype("int32")
    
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
    # Taster: CC or CGs

    taster_mask = (ethnicity_values == eth) & (genotype_values == GG)
    heatmap_data[eth, 0] = np.mean(taster_mask)

    # Non-taster: GG only
    nontaster_mask = (ethnicity_values == eth) & ((genotype_values == AG) | (genotype_values == AA))
    heatmap_data[eth, 1] = np.mean(nontaster_mask)

# Generate heatmap
sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="gray_r", ax=ax)

# Set title and axis labels
ax.set_title('rs4988235')

# Define Y-axis labels (Ethnicities)
ax.set_yticklabels(['European', 'African', 'Asian', "Latin American", 'Other'], rotation=20)

# Define X-axis labels (Genotypes)
ax.set_xticklabels(["Tolerant", "Intolerant"], rotation=20)

# Show the plot
plt.show()