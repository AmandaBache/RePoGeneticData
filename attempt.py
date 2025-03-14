import numpy as np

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

# Function to sample genotype given a specific ethnicity index
def sample_genotype(ethnicity_i):
    prob = snp_data[ethnicity_i]  # This row gives [p(AA), p(AG), p(GG)] for that ethnicity
    return np.random.choice([0, 1, 2], p=prob)

# Function to map a genotype to phenotype
def phenotype_numpy(genotype):
    # If genotype is AA (0) or AG (1), we assign phenotype 1 (taster); otherwise (GG) 0 (non-taster)
    return 1 if genotype in (0, 1) else 0

# Sample an ethnicity (0 to 7, uniformly)
ethnicity_i = np.random.choice(8, p=[0.125] * 8)
# Sample a genotype using the SNP probabilities for that ethnicity
g = sample_genotype(ethnicity_i)
# Compute the phenotype based on the genotype
ph = phenotype_numpy(g)

print("Sampled ethnicity:", ethnicity_i, "genotype:", g, "=> phenotype:", ph)