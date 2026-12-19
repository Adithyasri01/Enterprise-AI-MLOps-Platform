from scipy.stats import ks_2samp

def drift(train,test,features):
    return {c:float(ks_2samp(train[c],test[c]).statistic) for c in features}
