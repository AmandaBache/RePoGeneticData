import numpy as np
import pymc as pm
import aesara.tensor as at
import arviz as az
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pa
import warnings
warnings.filterwarnings('ignore')

#variables to change on different snp 
#can be 8 or 5
ethnicities_amount = 8
#indicates how many "people" are being sampled 
N = 1

#for lactose intolarance rs4988235: G = C and A = T in snpedia 

#allele pairs
AA=0 #can digest milk 
AG=1 #likely to digest milk 
GG=2 #lactose intolarance likely 

## allele pair names
allele_pairs = ["AA", "AG", "GG"]
pheno_pairs = [GG]

csvFile = "rs4988235.csv"
graphTitle = "rs4988235"
geneShort = "rs49"
graphLabels = ["Phenotype present", "Phenotype not present"]

#to automate data, keeps relevant rows 
#VERY IMPORTANT: only works on default ALFA Allele Frequency table from National Library of Medicine 
if (ethnicities_amount == 8):
    dataFrame = pa.read_csv(csvFile, usecols= [0,5,6,7])
    # remove rows with composite ethnicities 
    dataFrame = dataFrame[~dataFrame.iloc[:,0].isin(["Asian", "Other", "African"])]

    #remove row labels 
    dataFrame = dataFrame.drop(dataFrame.columns[0], axis= 1)

    #ethnicities 
    EUROPEAN = 0
    AFRICAN_OTHER = 1
    AFRICAN_AMERICAN = 2
    ASIAN_EAST = 3
    ASIAN_OTHER = 4
    LATIN_AMERICAN_AFRICAN = 5
    LATIN_AMERICAN_EURO = 6
    ASIAN_SOUTH = 7

    ETHNICITIES = [EUROPEAN, AFRICAN_OTHER, AFRICAN_AMERICAN,
                ASIAN_EAST, ASIAN_OTHER, LATIN_AMERICAN_AFRICAN,
                LATIN_AMERICAN_EURO, ASIAN_SOUTH]
    ETHNICITIES_NAMES = ["european", "african other", "african american",
                     "east asian", "other asian", "latin american\nafro-caribbean",
                     "latin american\neuropean", "south asian"]

if (ethnicities_amount == 5):
    dataFrame = pa.read_csv(csvFile, usecols= [0,2,5,6,7])
    #only keep composite + latin american 
    dataFrame = dataFrame[dataFrame.iloc[:,0].isin(["Asian", "European", "African", "Latin American 1", "Latin American 2", "Other"])]

    la1 = dataFrame.iloc[3,2:].to_numpy(dtype=float)
    la2 = dataFrame.iloc[4,2:].to_numpy(dtype=float)

    # Sample sizes
    n1 = dataFrame.iat[3,1]
    n2 = dataFrame.iat[4,1]

    # Weighted average
    latin_american_combined = (la1 * n1 + la2 * n2) / (n1 + n2)

    #remove both latin american rows 
    dataFrame = dataFrame.drop(index = [7,8]).reset_index(drop=True)
    #remove row labels 
    dataFrame = dataFrame.drop(dataFrame.columns[[0,1]], axis= 1)
    #add combined latin american row 
    dataFrame.loc[len(dataFrame)] = latin_american_combined

    #ethnicities 
    EUROPEAN = 0
    AFRICAN = 1
    ASIAN = 2
    OTHER = 3
    LATIN_AMERICAN = 4

    ETHNICITIES = [EUROPEAN, AFRICAN, ASIAN, OTHER, LATIN_AMERICAN]
    ETHNICITIES_NAMES = ["european", "african", "asian", "other", "latin american"]

#numpy array needed for analysis 
snp_data_csv = dataFrame.to_numpy()

#for debugging 
# print(snp_data_csv)

#model 
with pm.Model() as genomics:
    snp_data_tensor = at.as_tensor_variable(snp_data_csv)
  
    if (ethnicities_amount == 8):
        p=[0.125]*8
    else: 
        p=[0.2]*5
    
    ethnicity = [pm.Categorical('ethnicity'+str(i),p=p) for i in range(N)]
    
    #find probability of alleles based on ethnicity
    def alleleprobs(ethnicity):
        return snp_data_tensor[ethnicity]
    
    # genotype to phenotype function for NO 75% chance of having LI if GG
    """def phenotype(genotype):
        return at.any(at.stack([at.eq(genotype, val) for val in pheno_pairs])).astype("int32")"""
    
    # genotype to phenotype function for 75% chance of having LI if GG
    def phenotype75(genotype):
        return at.switch(at.eq(genotype, 2), 0.75, 0.0)
        
    geno = [pm.Deterministic('genotype'+str(i), pm.Categorical('allelepair'+str(i), p = alleleprobs(ethnicity[i]))) for i in range(N)]

    # phenotype function for NO 75% chance of having LI if GG
    # pheno = [pm.Deterministic('phenotype'+str(i), phenotype(geno[i])) for i in range(N)]
    
    # phenotype function for 75% chance of having LI if GG
    pheno = [pm.Bernoulli('phenotype'+str(i), p=phenotype75(geno[i]), dtype='int32') for i in range(N)]
    
    #if N = one then use "pheno[0]" otherwise use "at.stack(pheno)"
    obs = pm.DiracDelta("obs", pheno[0], observed = 1)

#to create trace 
with genomics:
    trace = pm.sample(cores=1, initvals={
        "ethnicity0": 0,
        "allelepair0": pheno_pairs[0],
    })

#to reuse trace 
# trace = az.from_netcdf('trace.netcdf')

#print(trace.posterior.keys())

# posterior samples - WITH knowledge
posterior = trace.posterior["ethnicity0"].values.flatten()

# prior sample, WITHOUT knowledge (1/8th risk per ethnicity)
prior = np.ones(ethnicities_amount) / ethnicities_amount

"""fig, ax = plt.subplots(figsize=(8, 4))  # (width=8, height=4 inches)

# Plotting a histogram of posterior samples (i.e., what the model *learned*)
posterior_counts, bins, _ = ax.hist(
    posterior,                                        # data to plot
    bins=np.arange(ethnicities_amount + 1) - 0.5,     # one bin per integer ID
    alpha=0.6,                                        # see-through bars
    label="Posterior",                                # legend label
    density=True                                      # normalize to probabilities (0–1)
)

# Plotting the prior as a dotted line (for comparison)
ax.plot(
    np.arange(ethnicities_amount),  # x-coordinates: 0 to 7 (or whatever length)
    prior,                          # y-coordinates: all equal (e.g., 1/8 = 0.125)
    color='black',                  # line color
    marker='o',                     # circle marker at each point
    linestyle='--',                 # dashed line
    linewidth=1.5,                  # thickness of line
    label="Prior"                   # legend label
)

# Making the x-axis show names instead of numbers
ax.set_xticks(np.arange(ethnicities_amount))
ax.set_xticklabels(ETHNICITIES_NAMES, rotation=20)

# Adding labels and title
ax.set_ylabel("Probability")
ax.set_title("Prior vs Posterior for Ethnicity")
ax.legend()                          # show the "Prior"/"Posterior" labels """
 
# Values from posterior
ethnicity_values = trace.posterior["ethnicity0"].values.flatten()
phenotype_values = trace.posterior["phenotype0"].values.flatten()

ethnicities_amount = len(ETHNICITIES_NAMES)
phenotypes = [0, 1]  # 0 = tolerant, 1 = intolerant

heatmap_data = np.zeros((ethnicities_amount, 2))

for e in range(ethnicities_amount):
    for p in phenotypes:
        heatmap_data[e, p] = np.mean((ethnicity_values == e) & (phenotype_values == p))

# Plot
fig, ax = plt.subplots(figsize=(4, 6))
sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="Greens", ax=ax)

ax.set_title("$p(E, P)$")
ax.set_yticklabels(ETHNICITIES_NAMES, rotation=20)
ax.set_xticklabels(["Phenotype Not Present", "Phenotype Present"], rotation=20)

# Show the plot
plt.tight_layout()
plt.show()