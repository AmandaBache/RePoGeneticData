import numpy as np
import pandas as pd

dataFile = pd.read_csv("dataTest.csv", usecols= [0,5,6,7])
# remove rows with composite ethnicities 
dataFile = dataFile[~dataFile.iloc[:,0].isin(["Asian", "Other", "African"])]
#only keep composite + latin american 
dataFile_composite = dataFile[dataFile.iloc[:,0].isin(["Asian", "European", "African", "Latin American 1", "Latin American 1"])]

snp_data_csv = dataFile.iloc[:,1:].to_numpy()
snp_data_composite = dataFile_composite.iloc[:,1:].to_numpy()


for x in snp_data_csv:
    print(x)

print("")

snp_data = np.array([[0.476297, 0.095492, 0.428211],
                        [0.512438, 0.084577, 0.402985],
                        [0.513035, 0.078794, 0.408171],
                        [0.154781, 0.383306, 0.461912],
                        [0.120743, 0.417957, 0.4613],
                        [0.449735, 0.098765, 0.451499],
                        [0.39761, 0.143651, 0.458739],
                        [0.366246, 0.162266, 0.471489]])

for x in snp_data:
    print(x)