from collections import OrderedDict
import numpy as np
import random
import pickle
import json
import sys
import os

mc_type = sys.argv[1]
target_type = sys.argv[2]
chrom = sys.argv[3]

window = 2001
whole_chroms = ["chr1","chr2","chr3","chr4","chr5","chr6","chr7","chr8","chr9","chr10","chr11","chr12","chr13","chr14","chr15","chr16","chr17","chr18","chr19","chr20","chr21","chr22"]

def chrom_length():
    chr_len = {}
    chr_len["chr1"] = 249250621
    chr_len["chr2"] = 243199373
    chr_len["chr3"] = 198022430
    chr_len["chr4"] = 191154276
    chr_len["chr5"] = 180915260
    chr_len["chr6"] = 171115067
    chr_len["chr7"] = 159138663
    chr_len["chr8"] = 146364022
    chr_len["chr9"] = 141213431
    chr_len["chr10"] = 135534747
    chr_len["chr11"] = 135006516
    chr_len["chr12"] = 133851895
    chr_len["chr13"] = 115169878
    chr_len["chr14"] = 107349540
    chr_len["chr15"] = 102531392
    chr_len["chr16"] = 90354753
    chr_len["chr17"] = 81195210
    chr_len["chr18"] = 78077248
    chr_len["chr19"] = 59128983
    chr_len["chr20"] = 63025520
    chr_len["chr21"] = 48129895
    chr_len["chr22"] = 51304566
    return chr_len


def run_tokenizer():
    nucleotides = ["N", "A", "T", "C", "G"]
    tokenizer = {}
    for fidx,fwd in enumerate(nucleotides):
        term = fwd 
        tidx = fidx
        tokenizer[term] = tidx
    print("the number of terms is " + str(len(tokenizer)))
    return tokenizer


def label_sequence(tokenizer, sequence, MAX_SEQ_LEN):
    X = np.zeros(MAX_SEQ_LEN)
    for i, ch in enumerate(sequence):
        term = ch
        X[i] = tokenizer[term]
    return X


def read_SNP():
    sample_num, SNPs = 0, []
    chr_len = chrom_length()
    #infile = open("./datasets/1KGCEU_qc.bim","r")
    infile = open("./datasets/evolution/snp.txt", "r")
    start,end = 0, chr_len[chrom]
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split("\t")
        #snp_chr,snp_pos,snp_id = "chr"+line[0],int(line[3]),line[1]
        #A1, A2 = line[4], line[5]
        snp_chr, snp_pos, A1, A2 = "chr"+line[0], int(line[1]), line[2], line[3]
        if snp_chr != chrom: continue
        snp_id = snp_chr + "_" + str(snp_pos)
        element = [snp_chr,snp_pos,snp_id,A1,A2]
        SNPs.append(element)
        sample_num += 1
    print("the number of SNP is %d" % sample_num)
    return SNPs


def extract_rare():
    SNPs = []
    fold_name = "/dcs05/lieber/hanlab/shan/data/gnomad/out"
    infile = open(fold_name + "/results.chr22.AF_nfe_maf_0.00001to0.0001.cols1-5.tsv", "r")
    for line in infile:
        line = line.strip("\n").split()
        chrom, position, snp_id, A1, A2 = line[0], int(line[1]), line[2], line[3], line[4]
        SNPs.append([chrom, position, snp_id, A1, A2])
    random.shuffle(SNPs)
    output = open("./datasets/rare_snp/chr22.txt", "w")
    for idx in range(0, 200000):
        chrom, position, snp_id, A1, A2 = SNPs[idx][0], SNPs[idx][1], SNPs[idx][2], SNPs[idx][3], SNPs[idx][4]
        output.write(chrom+"\t"+str(position)+"\t"+snp_id+"\t"+A1+"\t"+A2+"\t0.0001\n")
    SNPs = []
    fold_name = "/dcs05/lieber/hanlab/shan/data/gnomad/out"
    infile = open(fold_name + "/results.chr22.AF_nfe_maf_0.0001to0.001.cols1-5.tsv", "r")
    for line in infile:
        line = line.strip("\n").split()
        chrom, position, snp_id, A1, A2 = line[0], int(line[1]), line[2], line[3], line[4]
        SNPs.append([chrom, position, snp_id, A1, A2])
    random.shuffle(SNPs)
    for idx in range(0, 200000):
        chrom, position, snp_id, A1, A2 = SNPs[idx][0], SNPs[idx][1], SNPs[idx][2], SNPs[idx][3], SNPs[idx][4]
        output.write(chrom+"\t"+str(position)+"\t"+snp_id+"\t"+A1+"\t"+A2+"\t0.001\n")
    SNPs = []
    fold_name = "/dcs05/lieber/hanlab/shan/data/gnomad/out"
    infile = open(fold_name + "/results.chr22.AF_nfe_maf_0.001to0.01.cols1-5.tsv", "r")
    for line in infile:
        line = line.strip("\n").split()
        chrom, position, snp_id, A1, A2 = line[0], int(line[1]), line[2], line[3], line[4]
        SNPs.append([chrom, position, snp_id, A1, A2])
    random.shuffle(SNPs)
    for idx in range(0, 100000):
        chrom, position, snp_id, A1, A2 = SNPs[idx][0], SNPs[idx][1], SNPs[idx][2], SNPs[idx][3], SNPs[idx][4]
        output.write(chrom+"\t"+str(position)+"\t"+snp_id+"\t"+A1+"\t"+A2+"\t0.01\n")
    output.close()


def read_denovo():
    sample_num, SNPs = 0, {}
    chr_len = chrom_length()
    infile = open("./datasets/denovo_snp/denovo_snp.csv","r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split(",")
        snp_chr, snp_pos = line[0], int(line[1])
        A1, A2, snp_type = line[2], line[3], line[4]
        snp_id = snp_chr + "_" + str(snp_pos) + "_" + A1 + "_" + A2
        if snp_chr != chrom: continue
        if snp_type != "SNV": continue
        element = [snp_chr, snp_pos, snp_id, A1, A2]
        SNPs[snp_id] = element
    print("the number of SNP is %d" % len(SNPs))
    SNPs = list(SNPs.values())
    return SNPs


def read_rare():
    sample_num, SNPs = 0, []
    chr_len = chrom_length()
    infile = open("./datasets/rare_snp/chr22.txt","r")
    start,end = 0, chr_len["chr22"]
    for line in infile:
        line = line.strip("\n").split("\t")
        snp_chr, snp_pos, snp_id = line[0], int(line[1]), line[2]
        A1, A2 = line[3], line[4]
        if snp_chr != chrom or (snp_pos > end or snp_pos < start): continue
        key = snp_chr + "_" + str(snp_pos)
        element = [snp_chr, snp_pos, snp_id, A1, A2]
        SNPs.append(element)
        sample_num += 1
    print("the number of SNP is %d" % sample_num)
    return SNPs


def read_common():
    sample_num, SNPs = 0, []
    chr_len = chrom_length()
    infile = open("./datasets/common_snp/chr22.txt","r")
    start,end = 0, chr_len["chr22"]
    for line in infile:
        line = line.strip("\n").split("\t")
        snp_chr, snp_pos, snp_id = line[0], int(line[1]), line[2]
        A1, A2 = line[3], line[4]
        if snp_chr != chrom or (snp_pos > end or snp_pos < start): continue
        key = snp_chr + "_" + str(snp_pos)
        element = [snp_chr, snp_pos, snp_id, A1, A2]
        SNPs.append(element)
        sample_num += 1
    print("the number of SNP is %d" % sample_num)
    return SNPs


def read_autism():
    SNPs = {}
    chr_len = chrom_length()
    infile = open("./datasets/autism_snp/autism_snp.csv","r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split(",")
        variant = line[3][1:-1].split("_")
        snp_chr, snp_pos = variant[0], int(variant[1])
        A1, A2 = variant[2], variant[3]
        if len(A1) > 1 or len(A2) > 1: continue
        snp_id = snp_chr + "_" + str(snp_pos)# + "_" + A1 + "_" + A2
        if snp_chr != chrom: continue
        element = [snp_chr, snp_pos, snp_id, A1, A2]
        SNPs[snp_id] = element
    print("the number of SNP is %d" % len(SNPs))
    SNPs = list(SNPs.values())
    return SNPs


def read_SSC():
    SNPs = {}
    chr_len = chrom_length()
    infile = open("./datasets/SSC_snp/SSC_snp.txt","r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split(",")
        variant = line[2].split("_")
        try: snp_chr, snp_pos = variant[0], int(variant[1])
        except: continue
        A1, A2 = variant[2], variant[3]
        if len(A1) > 1 or len(A2) > 1: continue
        snp_id = snp_chr + "_" + str(snp_pos)
        if snp_chr != chrom: continue
        element = [snp_chr, snp_pos, snp_id, A1, A2]
        SNPs[snp_id] = element
    print("the number of SNP is %d" % len(SNPs))
    SNPs = list(SNPs.values())
    return SNPs


def read_SPARK():
    SNPs = {}
    chr_len = chrom_length()
    infile = open("./datasets/SPARK_snp/autism_snp.csv","r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split(",")
        variant = line[3][1:-1].split("_")
        snp_chr, snp_pos = variant[0], int(variant[1])
        A1, A2 = variant[2], variant[3]
        if len(A1) > 1 or len(A2) > 1: continue
        snp_id = snp_chr + "_" + str(snp_pos)
        if snp_chr != chrom: continue
        element = [snp_chr, snp_pos, snp_id, A1, A2]
        SNPs[snp_id] = element
    print("the number of SNP is %d" % len(SNPs))
    SNPs = list(SNPs.values())
    return SNPs


#read genome-wide CpG sites
def genome_plus_CpG(genome):
    cpg_sites = []
    chr_len = chrom_length()
    start,end = 0, chr_len[chrom]
    content = genome[chrom][start:end]
    index = content.find(mc_type, 0)
    while index >= 0:
        pos = index + start + 1
        cpg_id = chrom + "_" + str(pos)
        cpg_site = [cpg_id, pos]
        cpg_sites.append(cpg_site)
        index = content.find(mc_type, index+1)
    print("The number of plus sites is " + str(len(cpg_sites)))
    cpg_sites = sorted(cpg_sites, key=lambda element: element[1])
    return cpg_sites


def genome_minus_CpG(genome):
    nucleotides = {"N":"N", "A":"T", "T":"A", "C":"G", "G":"C"}
    cpg_sites = []
    chr_len = chrom_length()
    start, end = 0, chr_len[chrom]
    content = genome[chrom][start:end]
    complementary_type = nucleotides[mc_type[2]]+nucleotides[mc_type[1]]+nucleotides[mc_type[0]] 
    index = content.find(complementary_type, 0)
    while index >= 0:
        pos = index + start + 1 + 2 #2 moves index to last letter of mc_ctype
        cpg_id = chrom + "_" + str(pos)
        cpg_site = [cpg_id, pos]
        cpg_sites.append(cpg_site)
        index = content.find(complementary_type, index+1)
    print("The number of minus sites is " + str(len(cpg_sites)))
    cpg_sites = sorted(cpg_sites, key=lambda element: element[1])
    return cpg_sites


#search snps in CpG sites
def identify_CpG(snp_pos, batch_CpGs):
    length = 1000 - 1
    cpg_sites, start, end = [], 0, len(batch_CpGs)-1
    middle = int((start+end)/2)
    while start <= end:
        middle = int((start+end)/2)
        cpg_pos = batch_CpGs[middle][1]
        if snp_pos < cpg_pos-length: end = middle-1
        elif snp_pos > cpg_pos+length: start = middle+1
        else:
             for k in range(start,end+1):
                 cpg_pos = batch_CpGs[k][1]
                 if snp_pos > cpg_pos-length and snp_pos < cpg_pos+length:
                     cpg_site = batch_CpGs[k]
                     cpg_site.append(abs(cpg_pos-snp_pos))
                     cpg_sites.append(cpg_site)
             break
    if len(cpg_sites) > 1: cpg_sites = sorted(cpg_sites, key=lambda item: item[2])
    return cpg_sites


#generate features of genome-wide snps for positive strand
def read_plus_GWAS_DNA(genome):
    nucleotide_ind = {"N":0, "A":1, "T":2, "C":3, "G":4}
    sample_num,length = 0,int(window//2)
    reference_data, variation_data = [], []
    #SNPs = read_SNP()
    #SNPs = read_denovo()
    #SNPs = read_rare()
    #SNPs = read_autism()
    #SNPs = read_SSC()
    #SNPs = read_common()
    SNPs = read_SPARK()
    batch_CPGs = genome_plus_CpG(genome)
    for snp_site in SNPs:
        snp_chrom, snp_pos = snp_site[0], int(snp_site[1])
        snp_id, A1, A2 = snp_site[2], snp_site[3], snp_site[4]
        REF = genome[snp_chrom][snp_pos-1]
        if REF == A1: ALT = A2
        elif REF == A2: ALT = A1
        else:
            print(REF + "\t" + A1 + "\t" + A2)
            continue
        #get features for the positive strand
        cpg_sites = identify_CpG(snp_pos, batch_CPGs)
        if len(cpg_sites) == 0: continue
        for cpg_site in [cpg_sites[0]]:
            #read features for reference sequences
            cpg_id, cpg_pos = cpg_site[0], int(cpg_site[1])
            item = {"chrom":snp_chrom, "strand":"+", "cpg_pos":cpg_pos, "snp_pos":snp_pos, "alias":REF}
            reference_data.append(item)

            item = {"chrom":snp_chrom, "strand":"+", "cpg_pos":cpg_pos, "snp_pos":snp_pos, "alias":ALT}
            variation_data.append(item)
        sample_num = sample_num + 1
        if sample_num % 10000 == 0: print(sample_num)
    print("The number of variants is %d" % len(reference_data))
    os.system("mkdir ./datasets/SPARK_snp/nearest/"+mc_type+"/reference/")
    os.system("mkdir ./datasets/SPARK_snp/nearest/"+mc_type+"/variation/")
    json.dump(reference_data, open("./datasets/SPARK_snp/nearest/"+mc_type+"/reference/"+chrom+".json","w"))
    json.dump(variation_data, open("./datasets/SPARK_snp/nearest/"+mc_type+"/variation/"+chrom+".json","w"))


def read_minus_GWAS_DNA(genome):
    complementary_nucleotide = {"N":"N", "A":"T", "T":"A", "C":"G", "G":"C"}
    nucleotide_ind = {"N":0, "A":1, "T":2, "C":3, "G":4}
    sample_num,length = 0,int(window//2)
    reference_data, variation_data = [], []
    #SNPs = read_SNP()
    #SNPs = read_denovo()
    #SNPs = read_rare()
    #SNPs = read_autism()
    #SNPs = read_SSC()
    #SNPs = read_common()
    SNPs = read_SPARK()
    batch_CPGs = genome_minus_CpG(genome)
    for snp_site in SNPs:
        snp_chrom, snp_pos = snp_site[0], int(snp_site[1])
        snp_id, A1, A2 = snp_site[2], snp_site[3], snp_site[4]
        REF = genome[snp_chrom][snp_pos-1]
        if REF == A1: ALT = A2
        elif REF == A2: ALT = A1
        else: continue
        #get features for the positive strand
        cpg_sites = identify_CpG(snp_pos,batch_CPGs)
        if len(cpg_sites) == 0: continue
        for cpg_site in [cpg_sites[0]]:
            #read features for reference sequences
            cpg_id, cpg_pos = cpg_site[0], int(cpg_site[1])
            item = {"chrom":snp_chrom, "strand":"-", "cpg_pos":cpg_pos, "snp_pos":snp_pos, "alias":REF}
            reference_data.append(item)

            item = {"chrom":snp_chrom, "strand":"-", "cpg_pos":cpg_pos, "snp_pos":snp_pos, "alias":ALT}
            variation_data.append(item)
        sample_num = sample_num + 1
        if sample_num % 10000 == 0: print(sample_num)
    print("The number of variants is %d"%sample_num)
    os.system("mkdir ./datasets/SPARK_snp/nearest/minus_"+mc_type+"/reference/")
    os.system("mkdir ./datasets/SPARK_snp/nearest/minus_"+mc_type+"/variation/")
    json.dump(reference_data, open("./datasets/SPARK_snp/nearest/minus_"+mc_type+"/reference/"+chrom+".json","w"))
    json.dump(variation_data, open("./datasets/SPARK_snp/nearest/minus_"+mc_type+"/variation/"+chrom+".json","w"))


def read_plus_sequence(genome):
    nucleotide_ind = {"N":0, "A":1, "T":2, "C":3, "G":4}
    sample_num,length = 0,int(window//2)
    sequence_data = {}
    #SNPs = read_SNP()
    SNPs = read_denovo()
    output = open("./outputs/Motif/Denovo_SNP/PPM/SNP_TFBS/snmC-seq3_"+mc_type+"/"+chrom+".txt", "w")
    batch_CPGs = genome_plus_CpG(genome)
    for snp_site in SNPs:
        snp_chrom, snp_pos = snp_site[0], int(snp_site[1])
        snp_id, A1, A2 = snp_site[2], snp_site[3], snp_site[4]
        REF = genome[snp_chrom][snp_pos-1]
        if REF == A1: ALT = A2
        elif REF == A2: ALT = A1
        else:
            print(REF + "\t" + A1 + "\t" + A2)
            continue
        #get features for the positive strand
        cpg_sites = identify_CpG(snp_pos,batch_CPGs)
        if len(cpg_sites) == 0: continue
        for cpg_site in [cpg_sites[0]]:
            #read features for reference sequences
            cpg_id, cpg_pos = cpg_site[0], int(cpg_site[1])
            start, stop = cpg_pos - 1000, cpg_pos + 1000 + 1
            sequence = genome[chrom][start-1:stop-1]
            sequence_data[snp_pos] = chrom+"_"+str(start)+"_"+str(stop)
    for key in sequence_data.keys():
        sequence_name = sequence_data[key]
        output.write(str(key) + "\t")
        output.write(sequence_name + "\n")
    output.close()


def obtain_complementary_sequence():
    nucleotide = ["A","T","C","G","N"]
    complementary = {"A":"T", "T":"A", "C":"G", "G":"C", "N":"N"}
    complementary_sequence = {}
    for i in nucleotide:
        for j in nucleotide:
            for k in nucleotide:
                for m in nucleotide:
                    for n in nucleotide:
                        for l in nucleotide:
                            sequence = str(i) + str(j) + str(k) + str(m) + str(n) + str(l)
                            complementary_sequence[sequence] = str(complementary[l])\
                                +str(complementary[n])+str(complementary[m])+str(complementary[k])\
                                +str(complementary[j])+str(complementary[i])
    return complementary_sequence


def read_GENOME():
    complementary_nucleotide = {"A":"T", "T":"A", "C":"G", "G":"C", "N":"N"}
    tokenizer = run_tokenizer()
    complementary_sequence = obtain_complementary_sequence()
    genome = np.load("./datasets/backup/genome.npy",allow_pickle=True).item()
    chromo = ""
    for idx in range(0, len(genome[chrom]) // 6000+1):
        start, stop = idx * 6000, min((idx+1) * 6000, len(genome[chrom]))
        print(start, stop)
        sequence = genome[chrom][start:stop]
        complementary = ""
        if len(sequence) == 6000:
            for i in range(0, 6000, 6):
                complementary = complementary_sequence[sequence[i:i+6]] + complementary
        else:
            for i, ch in enumerate(sequence):
                complementary = complementary_nucleotide[ch] + complementary
        #sequence = label_sequence(tokenizer, complementary, len(complementary))
        chromo = sequence + chromo
    np.save("./datasets/backup/hg19_genome/complementary/"+chrom, chromo, allow_pickle=True)
    return genome


if __name__=="__main__":
    #SNPs = read_autism()
    #extract_rare()
    genome = np.load("./datasets/backup/hg38_genome.npy",allow_pickle=True).item()
    read_plus_GWAS_DNA(genome)
    #read_minus_GWAS_DNA(genome)
    #genome,complementary_genome = read_GENOME()
    #read_plus_sequence(genome)
