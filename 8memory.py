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
                        [0.108911, 0.366337, 0.524752],   # African
                        [0.184594, 0.334753, 0.480653],   # African American
                        [0.0199,   0.681592, 0.298507],   # East Asian
                        [0.08,     0.54,     0.38],       # Other Asian
                        [0.293801, 0.177898, 0.528302],   # Latin American 1
                        [0.162283, 0.380526, 0.457191],   # Latin American 2
                        [0.494737, 0.115789, 0.389474],   # South Asian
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
CC=0 #bad 
TT=1 #good
CT=2 #good

## allele pair names
allele_pairs = ["CC", "TT", "CT"]

with pm.Model() as genomics:
    snp_data_tensor = at.as_tensor_variable(snp_data)

    N = 1
    ethnicity = [pm.Categorical('ethnicity'+str(i),p=[0.125]*8) for i in range(N)]
    
    #find probability of alleles based on ethnicity
    def rs17_alleleprobs(ethnicity):
        return snp_data_tensor[ethnicity]
    
    #genotype to phenotype
    def rs17_pheno(genotype):
        return at.any(at.eq(genotype, CT) | at.eq(genotype, TT)).astype("int32") # 1: good, 0: bad
    
    rs49_genotype = [pm.Deterministic('rs17_genotype'+str(i), pm.Categorical('rs17_allelepair'+str(i), p = rs17_alleleprobs(ethnicity[i]))) for i in range(N)]
    
    rs49_phenotype = [pm.Deterministic('rs17_phenotype'+str(i), rs17_pheno(rs49_genotype[i])) for i in range(N)]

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
genotype_values = trace.posterior['rs17_genotype0'].values.flatten()

for eth in range(8):
    # Intolerant: GG
    good = (ethnicity_values == eth) & ((genotype_values == CT)| (genotype_values == TT))
    heatmap_data[eth, 0] = np.mean(good)

    # Intolerant: AA or AG
    bad = (ethnicity_values == eth) & ((genotype_values == CC))
    heatmap_data[eth, 1] = np.mean(bad)

# Generate heatmap
sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="gray_r", ax=ax)

# Set title and axis labels
ax.set_title('rs17822931')

# Define Y-axis labels (Ethnicities)
ax.set_yticklabels(["European", "African", "African American",
                     "East Asian", "Other Asian", "LA Afro-Caribbean",
                     "LA European", "South Asian"], rotation=20)

# Define X-axis labels (Genotypes)
ax.set_xticklabels(["Good Retention", "Reduced Retention"], rotation=20)

# Show the plot
plt.show()