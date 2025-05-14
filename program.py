import numpy as np
import pymc as pm
import aesara.tensor as at
import arviz as az
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pa
import warnings
warnings.filterwarnings('ignore')

# Variables to change on different snp 
# Can be 8 or 5
ethnicities_amount = 0

# Indicates how many "people" are being sampled 
N = 1

# 1 = sample for phenotype, 0 = sample for no phenotype 
samplePheno = 0

# Indicates whether deterministic or Bernoulli is used for sampling in addition to what genotype --> phenotype function is used
phenoPropKnown = True

# Genotypes 
REF = 0 #reference homozygenous genotype 
ALT = 1 #Alt homozygenous genotype 
HETRO = 2 # Heterozygenous genotype 

# Allele pair names
allele_pairs = []

# If no data on propability of phenotype given a genotype, should still contain one valid value for sampling for verification of the pymc model 
# Pheno pairs should contain genotypes used to define the phenotype ehile no_pheno_pairs is used for when sampling for no phenotype 
pheno_pairs = []
no_pheno_pairs = []

# If data is found on propability of phenotype given a genotype, should correspond to genotypes in ordering ie REF = 0, ALT = 1 and HETRO = 2
# Otherwise should correpond to binary genotype -> phenotype mapping ie 0 for no phenotype or 1 for phenotype depending on genotype 
pheno_prop = []

csvFile = ""
graphTitle = ""
geneShort = ""
graphLabelsPosterior = ["Phenotype Not Present","Phenotype Present"]

# To automate data, keeps relevant rows 
# VERY IMPORTANT: only works on default ALFA Allele Frequency table from National Library of Medicine 
if (ethnicities_amount == 8):
    p_ethnicity = 0.125
    dataFrame = pa.read_csv(csvFile, usecols= [0,5,6,7])
    # Remove rows with composite ethnicities 
    dataFrame = dataFrame[~dataFrame.iloc[:,0].isin(["Asian", "Other", "African"])]

    # Remove row labels 
    dataFrame = dataFrame.drop(dataFrame.columns[0], axis= 1)

    # Ethnicities 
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
    ETHNICITIES_NAMES = ["European", "African Other", "African American",
                     "East Asian", "Other Asian", "Latin American\nAfro-Caribbean",
                     "Latin American\nEuropean", "South Asian"]

if (ethnicities_amount == 5):
    dataFrame = pa.read_csv(csvFile, usecols= [0,2,5,6,7])
    p_ethnicity = 0.2
    #Only keep composite + Latin American 
    dataFrame = dataFrame[dataFrame.iloc[:,0].isin(["Asian", "European", "African", "Latin American 1", "Latin American 2", "Other"])]

    la1 = dataFrame.iloc[3,2:].to_numpy(dtype=float)
    la2 = dataFrame.iloc[4,2:].to_numpy(dtype=float)

    # Sample sizes
    n1 = dataFrame.iat[3,1]
    n2 = dataFrame.iat[4,1]

    # Weighted average
    latin_american_combined = (la1 * n1 + la2 * n2) / (n1 + n2)

    # Remove both Latin American rows 
    dataFrame = dataFrame.drop(index = [7,8]).reset_index(drop=True)
    # Remove row labels 
    dataFrame = dataFrame.drop(dataFrame.columns[[0,1]], axis= 1)
    # Add combined Latin American row 
    dataFrame.loc[len(dataFrame)] = latin_american_combined

    # Ethnicities 
    EUROPEAN = 0
    AFRICAN = 1
    ASIAN = 2
    OTHER = 3
    LATIN_AMERICAN = 4

    ETHNICITIES = [EUROPEAN, AFRICAN, ASIAN, OTHER, LATIN_AMERICAN]
    ETHNICITIES_NAMES = ["European", "African", "Asian", "Other", "Latin American"]

# Numpy array needed for analysis 
snp_data_csv = dataFrame.to_numpy()

# Model 
with pm.Model() as genomics:
    snp_data_tensor = at.as_tensor_variable(snp_data_csv)
  
    if (ethnicities_amount == 8):
        p=[p_ethnicity]*8
    else: 
        p=[p_ethnicity]*5
    
    ethnicity = [pm.Categorical('ethnicity'+str(i),p=p) for i in range(N)]
    
    # Find probability of alleles based on ethnicity
    def alleleprobs(ethnicity):
        return snp_data_tensor[ethnicity]
    
    # Genotype to phenotype function for unknown phenotype propability 
    def phenotypePropUnknown(genotype):
        return at.any(at.stack([at.eq(genotype, val) for val in pheno_pairs])).astype("int32")
    
    # Genotype to phenotype function for known phenotype propability 
    def phenotypePropKnown(genotype):
        return at.switch(
            at.eq(genotype, REF), pheno_prop[REF],
            at.switch(at.eq(genotype, ALT), pheno_prop[ALT], pheno_prop[HETRO])
        )
        
    geno = [pm.Deterministic('genotype'+str(i), pm.Categorical('allelepair'+str(i), p = alleleprobs(ethnicity[i]))) for i in range(N)]

    if (phenoPropKnown):
        pheno = [pm.Bernoulli('phenotype'+str(i), p=phenotypePropKnown(geno[i]), dtype='int32') for i in range(N)]
    else:
        pheno = [pm.Deterministic('phenotype'+str(i), phenotypePropUnknown(geno[i])) for i in range(N)]
    
    #if N = 1 then use "pheno[0]" otherwise use "at.stack(pheno)"
    obs = pm.DiracDelta("obs", pheno[0], observed = samplePheno)

# Create trace 
with genomics:
    trace = pm.sample(cores=1, initvals={
        "ethnicity0": 0,
        "allelepair0": pheno_pairs[0] if samplePheno == 1 else no_pheno_pairs[0],
    })

# Save trace in memory
# trace.to_netcdf('trace.netcdf')

# To reuse trace 
# trace = az.from_netcdf('trace.netcdf')

#Setup 
#ethnicities_amount = len(ETHNICITIES_NAMES)
allele = [REF, ALT, HETRO] 

# Prior Heatmap
heatmap_prior = np.zeros((ethnicities_amount, 3))

for e in range(ethnicities_amount):
    for i, a in enumerate(allele):
        heatmap_prior[e, i] = p_ethnicity * snp_data_csv[e, a]

fig, ax = plt.subplots(figsize=(4, 6))
sns.heatmap(heatmap_prior, annot=True, fmt=".3f", cmap="Greens", ax=ax)

ax.set_title(graphTitle + " \nP(e, g) ∀ eϵE, gϵG")
ax.set_xticklabels(allele_pairs, rotation=20)
ax.set_yticklabels(ETHNICITIES_NAMES, rotation=20)

plt.tight_layout()

# Joint Distribution Heatmap
heatmap_dist = np.zeros((ethnicities_amount, 2))
phenotypes = [0, 1]  # 0 = no phenotpe, 1 = phenotype

P_phenotype_given_allele = {
    REF: [1 - pheno_prop[REF], pheno_prop[REF]],
    ALT: [1 - pheno_prop[ALT], pheno_prop[ALT]],
    HETRO: [1 - pheno_prop[HETRO], pheno_prop[HETRO]],
}

for e in range(ethnicities_amount):
    for a in allele:
        p_geno_given_eth = snp_data_csv[e, a]
        for p in phenotypes:
            heatmap_dist[e, p] += p_ethnicity * p_geno_given_eth * P_phenotype_given_allele[a][p]

fig, ax = plt.subplots(figsize=(4, 6))
heatmap_dist /= heatmap_dist.sum()
sns.heatmap(heatmap_dist, annot=True, fmt=".2f", cmap="Greens", ax=ax)

ax.set_title(graphTitle + "\nP(e,o) ∀ eϵE, oϵO")
ax.set_xticklabels(graphLabelsPosterior, rotation=20)
ax.set_yticklabels(ETHNICITIES_NAMES, rotation=20)

plt.tight_layout()

# Posterior Heatmap
ethnicity_values = trace.posterior["ethnicity0"].values.flatten()
phenotype_values = trace.posterior["phenotype0"].values.flatten()

heatmap_post = np.zeros((ethnicities_amount, 2))

for e in range(ethnicities_amount):
    for p in phenotypes:
        heatmap_post[e, p] = np.mean((ethnicity_values == e) & (phenotype_values == p))

fig, ax = plt.subplots(figsize=(4, 6))
sns.heatmap(heatmap_post, annot=True, fmt=".2f", cmap="Greens", ax=ax)

ax.set_title(graphTitle + "\nP(e|o) ∀ eϵE, oϵO")
ax.set_xticklabels(graphLabelsPosterior, rotation=20)
ax.set_yticklabels(ETHNICITIES_NAMES, rotation=20)

plt.tight_layout()

# Maximum Output Privacy
joint = heatmap_dist
cond_E_given_P = joint / joint.sum(axis=0, keepdims=True)
per_output_max = cond_E_given_P.max(axis=0)
max_output_privacy = per_output_max.max()
print(f"Maximum output privacy = {max_output_privacy:.4f}")

# Bayes Vulnerability
joint_post = heatmap_post
phenotype_marginal = joint_post.sum(axis=0)  # shape: (2,)

bayes_vuln = 0
for p in range(2):
    if phenotype_marginal[p] == 0:
        continue
    # P(E|P) = joint / marginal
    post_e_given_p = joint_post[:, p] / phenotype_marginal[p]
    max_guess = np.max(post_e_given_p)
    bayes_vuln += max_guess * phenotype_marginal[p]
print("Bayes' Vulnerability:", round(bayes_vuln, 4))

plt.show()