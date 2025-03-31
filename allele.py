import pandas as pa

# this file is probably entirely unnecessary as we cannot automate the insertion of allele pairs in the phenotype function and the graphic data. this needs to be an automatic process.
# read the data only containing the name, and allele pair probability
dataFile = pa.read_csv("dataTest.csv", usecols= [0,5,6,7])
# read columns 3 and 4 to access the allele values
allele = pa.read_csv("dataTest.csv", usecols= [3,4], header=None)

# remove rows with composite ethnicities (8 ethnicities)
dataFile = dataFile[~dataFile.iloc[:,0].isin(["Asian", "Other", "African"])]
#only keep composite + latin american (5 ethnicities)
dataFile_composite = dataFile[dataFile.iloc[:,0].isin(["Asian", "European", "African", "Latin American 1", "Latin American 2"])]

# save 8 ethnicities to a working array
snp_data_csv = dataFile.iloc[:,1:].to_numpy()
# save 5 ethniticies to a working array
snp_data_composite = dataFile_composite.iloc[:,1:].to_numpy()

# extract allele values 
allele_pairs = [
    str(allele.iloc[0, 0])[0] + str(allele.iloc[0, 0])[0],  # "Ref HMOZ"
    str(allele.iloc[0, 1])[0] + str(allele.iloc[0, 1])[0],  # "Alt HMOZ"
    str(allele.iloc[0, 0])[0] + str(allele.iloc[0, 1])[0],  # "HTRZ"
]
print(allele_pairs)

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