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

## 1 = sample for phenotype, 0 = sample for no phenotype 
samplePheno = 0

##indicates whether deterministic or Bernoulli is used for sampling in addition to what genotype --> phenotype function is used
phenoPropKnown = True

#genotypes 
REF=0 #reference homozygenous genotype 
ALT=1 #Alt homozygenous genotype 
HETRO=2 # Heterozygenous genotype 

## allele pair names
allele_pairs = ["CC", "TT", "CT"]
## if no data on propability of phenotype given a genotype, should still contain one valid value for sampling for verification of the pymc model 
## pheno pairs should contain genotypes used to define the phenotype ehile no_pheno_pairs is used for when sampling for no phenotype 
pheno_pairs = [ALT, HETRO]
no_pheno_pairs = [REF]
## if data is found on propability of phenotype given a genotype, should correspond to genotypes in ordering ie REF = 0, ALT = 1 and HETRO = 2
##Otherwise should correpond to binary genotype -> phenotype mapping ie 0 for no phenotype or 1 for phenotype depending on genotype 
pheno_prop = [0.75, 0, 0.25]

csvFile = "rs17070145.csv"
graphTitle = "rs17070145"
geneShort = "rs17"
graphLabelsPosterior = ["Phenotype Not Present","Phenotype Present"]

#to automate data, keeps relevant rows 
#VERY IMPORTANT: only works on default ALFA Allele Frequency table from National Library of Medicine 
if (ethnicities_amount == 8):
    p_ethnicity = 0.125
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
    ETHNICITIES_NAMES = ["European", "African Other", "African American",
                     "East Asian", "Other Asian", "Latin American\nAfro-Caribbean",
                     "Latin American\nEuropean", "South Asian"]

if (ethnicities_amount == 5):
    dataFrame = pa.read_csv(csvFile, usecols= [0,2,5,6,7])
    p_ethnicity = 0.2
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
        p=[p_ethnicity]*8
    else: 
        p=[p_ethnicity]*5
    
    ethnicity = [pm.Categorical('ethnicity'+str(i),p=p) for i in range(N)]
    
    #find probability of alleles based on ethnicity
    def alleleprobs(ethnicity):
        return snp_data_tensor[ethnicity]
    
    # genotype to phenotype function for unknown phenotype propability 
    def phenotypePropUnknown(genotype):
        return at.any(at.stack([at.eq(genotype, val) for val in pheno_pairs])).astype("int32")
    
    # genotype to phenotype function for known phenotype propability 
    def phenotypePropKnown(genotype):
        return at.switch(
            at.eq(genotype, REF), pheno_prop[REF],
            at.switch(at.eq(genotype, ALT), pheno_prop[ALT], pheno_prop[HETRO])
        )
        
    geno = [pm.Deterministic('genotype'+str(i), pm.Categorical('allelepair'+str(i), p = alleleprobs(ethnicity[i]))) for i in range(N)]

    
    if(phenoPropKnown):
        pheno = [pm.Bernoulli('phenotype'+str(i), p=phenotypePropKnown(geno[i]), dtype='int32') for i in range(N)]

    else:
        pheno = [pm.Deterministic('phenotype'+str(i), phenotypePropUnknown(geno[i])) for i in range(N)]

    
    #if N = 1 then use "pheno[0]" otherwise use "at.stack(pheno)"
    #obs = pm.DiracDelta("obs", pheno[0], observed = samplePheno)


# to create trace 
with genomics:
    trace = pm.sample(cores=1, initvals={
        "ethnicity0": 0,
        "allelepair0": pheno_pairs[0] if samplePheno == 1 else no_pheno_pairs[0],
    })

# save trace in memory
# trace.to_netcdf('trace.netcdf')

#to reuse trace 
# trace = az.from_netcdf('trace.netcdf')

#print(trace.posterior.keys())

#Setup 
#ethnicities_amount = len(ETHNICITIES_NAMES)
allele = [REF, ALT, HETRO]  # GG, AA, AG

#for creating prior heatmap showing joint distributino of ethnicity and genotypes 
heatmap_prior = np.zeros((ethnicities_amount, 3))

# For each ethnicity
for e in range(ethnicities_amount):
    # For each genotype
    for i, a in enumerate(allele):
        heatmap_prior[e, i] = p_ethnicity * snp_data_csv[e, a]

fig, ax = plt.subplots(figsize=(4, 6))
sns.heatmap(heatmap_prior, annot=True, fmt=".3f", cmap="Greens", ax=ax)

ax.set_title(graphTitle + " \nP(e, g) ∀ eϵE, gϵG")
ax.set_xticklabels(allele_pairs, rotation=20)
ax.set_yticklabels(ETHNICITIES_NAMES, rotation=20)

plt.tight_layout()

#for creating heatmap showing joint distribution of ethnicity and phenotypes 
heatmap_dist = np.zeros((ethnicities_amount, 2))
phenotypes = [0, 1]  # 0 = no phenotpe, 1 = phenotype

P_phenotype_given_allele = {
    REF: [1 - pheno_prop[REF], pheno_prop[REF]],
    ALT: [1 - pheno_prop[ALT], pheno_prop[ALT]],
    HETRO: [1 - pheno_prop[HETRO], pheno_prop[HETRO]],
}

# For each ethnicity
for e in range(ethnicities_amount):
    # For each genotype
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

# Maximum Output Privacy
joint = heatmap_dist
cond_E_given_P = joint / joint.sum(axis=0, keepdims=True)
per_output_max = cond_E_given_P.max(axis=0)
max_output_privacy = per_output_max.max()
print(f"Maximum output privacy = {max_output_privacy:.4f}")

# Heatmap of posterior 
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

# Show the plot
plt.tight_layout()
#plt.show()

# Bayes' Vulnerability, outcomment observation in model to work properly 
joint_post = heatmap_post
# Compute marginal over phenotype
phenotype_marginal = joint_post.sum(axis=0)  # shape: (2,)

# Bayes' vulnerability calculation
"""bayes_vuln = 0
for p in range(2):
    if phenotype_marginal[p] == 0:
        continue
    # P(E|P) = joint / marginal
    post_e_given_p = joint_post[:, p] / phenotype_marginal[p]
    max_guess = np.max(post_e_given_p)
    bayes_vuln += max_guess * phenotype_marginal[p]

print("Bayes' Vulnerability:", round(bayes_vuln, 4))"""

# # Show the plot
# plt.tight_layout()
plt.show()