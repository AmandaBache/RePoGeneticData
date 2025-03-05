import numpy as numpy 

#data for allele pairs of different ethnicities 
snp_data = numpy.array([[0.476297, 0.095492, 0.428211],
                        [0.512438, 0.084577, 0.402985],
                        [0.513035, 0.078794, 0.408171],
                        [0.154781, 0.383306, 0.461912],
                        [0.120743, 0.417957, 0.4613],
                        [0.449735, 0.098765, 0.451499],
                        [0.39761, 0.143651, 0.458739],
                        [0.366246, 0.162266, 0.471489],
                        [0.400981, 0.158808, 0.440211]])

#ethnicities 
EUROPEAN = 0
AFRICAN_OTHER = 1
AFRICAN_AMERICAN = 2
ASIAN_EAST = 3
ASIAN_OTHER = 4
LATIN_AMERICAN_AFRICAN = 5
LATIN_AMERICAN_EURO = 6
ASIAN_SOUTH = 7
OTHER = 8

ETHNICITIES = [ EUROPEAN, AFRICAN_OTHER, AFRICAN_AMERICAN,
                ASIAN_EAST, ASIAN_OTHER, LATIN_AMERICAN_AFRICAN,
                  LATIN_AMERICAN_EURO, ASIAN_SOUTH, OTHER]
ETHNICITIES_NAMES = ["european", "african other", "african american",
                     "east asian", "other asian", "latin american afro-caribbean"
                     "latin american european", "south asian", "other"]

#allele pairs
AA=0 #1.9 risk 
AG=1 #slightly increased risk 
GG=2 #normal risk 

## allele pair names
allele_pairs = ["AA", "AG", "GG"]







