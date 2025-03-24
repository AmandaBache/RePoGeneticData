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
                        [0.965217, 0.0, 0.034783],       # African Others
                        [0.775157, 0.018868, 0.205975],  # African American
                        [0.985437, 0.0, 0.014563],       # Asian
                        [0.987179, 0.0, 0.012821],       # East Asian
                        [0.98, 0.0, 0.02],               # Other Asian
                        [0.452991, 0.153846, 0.393162],  # Latin American 1
                        [0.635375, 0.049407, 0.315217],  # Latin American 2
                        [0.747126, 0.045977, 0.206897]   # South Asian
                    ])

#ethnicities 
EUROPEAN = 0
AFRICAN = 1
AFRICAN_AMERICAN = 2
ASIAN_EAST = 3
ASIAN_OTHER = 4
LATIN_AMERICAN_AFRICAN = 5
LATIN_AMERICAN_EURO = 6
ASIAN_SOUTH = 7

ETHNICITIES = [ EUROPEAN, AFRICAN, AFRICAN_AMERICAN,
                ASIAN_EAST, ASIAN_OTHER, LATIN_AMERICAN_AFRICAN,
                LATIN_AMERICAN_EURO, ASIAN_SOUTH]
ETHNICITIES_NAMES = ["european", "african", "african american",
                     "east asian", "other asian", "latin american afro-caribbean",
                     "latin american european", "south asian"]

#allele pairs
GG=0 #1.9 risk 
AA=1 #slightly increased risk 
AG=2 #normal risk 

## allele pair names
allele_pairs = ["GG", "AA", "AG"]

with pm.Model() as genomics:
    snp_data_tensor = at.as_tensor_variable(snp_data)

    N = 1
    ethnicity = [pm.Categorical('ethnicity'+str(i),p=[0.125]*8) for i in range(N)]
    
    #find probability of alleles based on ethnicity
    def rs49_alleleprobs(ethnicity):
        return snp_data_tensor[ethnicity]
    
    #genotype to phenotype
    def rs49_pheno(genotype):
        return at.any(at.eq(genotype, GG)).astype("int32") # 1: intolerant, 0: tolerant
    
    rs49_genotype = [pm.Deterministic('rs49_genotype'+str(i), pm.Categorical('rs49_allelepair'+str(i), p = rs49_alleleprobs(ethnicity[i]))) for i in range(N)]
    
    rs49_phenotype = [pm.Deterministic('rs49_phenotype'+str(i), rs49_pheno(rs49_genotype[i])) for i in range(N)]

    #obs = pm.DiracDelta("obs", rs39_phenotype, observed = [1])
  
with genomics:
    trace = pm.sample(cores=1)
    
pm.plot_posterior(trace, var_names = ["ethnicity0"])
# trace = az.from_netcdf('trace.netcdf')


# Create figure
fig, ax = plt.subplots(1, 1, figsize=(5, 5), constrained_layout=True)

heatmap_data = np.zeros((8, 2))

# Flatten arrays for easier indexing
ethnicity_values = trace.posterior['ethnicity0'].values.flatten()
genotype_values = trace.posterior['rs49_genotype0'].values.flatten()

for eth in range(8):
    # Intolerant: GG
    intolerant = (ethnicity_values == eth) & ((genotype_values == GG))
    heatmap_data[eth, 0] = np.mean(intolerant)

    # Intolerant: AA or AG
    tolerant = (ethnicity_values == eth) & ((genotype_values == AA) | (genotype_values == AG))
    heatmap_data[eth, 1] = np.mean(tolerant)

# Generate heatmap
sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="gray_r", ax=ax)

# Set title and axis labels
ax.set_title('rs4988235')

# Define Y-axis labels (Ethnicities)
ax.set_yticklabels(["European", "African", "African american",
                     "East asian", "Other asian", "Latin american afro-caribbean",
                     "latin american european", "South asian"], rotation=20)

# Define X-axis labels (Genotypes)
ax.set_xticklabels(["Tolerant", "Intolerant"], rotation=20)

# Show the plot
plt.show()