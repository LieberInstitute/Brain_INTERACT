from collections import OrderedDict
from tokenization import Tokenizer
from scipy.stats import pearsonr, spearmanr
import numpy as np
import random
import gzip
import os
import sys
import json

#target_donor = sys.argv[1]
target_type = sys.argv[1]
input_chrom = sys.argv[2]

hg38_len = {"chr1":248956422,"chr2":242193529,"chr3":198295559,"chr4":190214555,"chr5":181538259,"chr6":170805979,
           "chr7":159345973,"chr8":145138636,"chr9":138394717,"chr10":133797422,"chr11":135086622,"chr12":133275309,
           "chr13":114364328,"chr14":107043718,"chr15":101991189,"chr16":90338345,"chr17":83257441,"chr18":80373285,
           "chr19":58617616,"chr20":64444167,"chr21":46709983,"chr22":50818468}
hg19_len = {"chr1":249250621,"chr2":243199373,"chr3":198022430,"chr4":191154276,"chr5":180915260,"chr6":171115067,
           "chr7":159138663,"chr8":146364022,"chr9":141213431,"chr10":135534747,"chr11":135006516,"chr12":133851895,
           "chr13":115169878,"chr14":107349540,"chr15":102531392,"chr16":90354753,"chr17":81195210,"chr18":78077248,
           "chr19":59128983,"chr20":63025520,"chr21":48129895,"chr22":51304566}


def read_taxonomy():
    taxonomy, cell_types, sub_types = {}, {}, {}
    infile = open("./snm3Cseq/table-S4-cell-type-taxonomy.tsv", "r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split("\t")
        type_idx, sub_type, major_type, cell_class, infor = line[0], line[1], line[2], line[3], line[-1]
        if "/" in major_type: major_type = major_type.replace("/","")
        taxonomy[type_idx] = [sub_type, major_type, cell_class, infor]
        if major_type not in cell_types.keys(): cell_types[major_type] = []
        cell_types[major_type].append(sub_type)
        sub_types[sub_type] = major_type
    print("The number of cell_types is " + str(len(taxonomy)))
    return taxonomy, cell_types, sub_types


def read_cell_meta():
    donor_names = ["H1930001", "H1930002", "H1930004"]
    taxonomy, cell_types, sub_types = read_taxonomy()
    cell_meta, type_data = {}, {}
    infile = open("./snm3Cseq/table-S5-cell-meta.csv", "r")
    line = infile.readline()
    for cell_idx,line in enumerate(infile):
        line = line.strip("\n").split(",")
        cell_name, donor, region_name, tech, type_idx = line[0], int(line[6]), line[7], line[8], line[9]
        if donor == 3: donor = 4
        donor = "H193000" + str(donor)
        #if donor != target_donor: continue
        if type_idx == "N/A": continue
        cell_meta[cell_name] = [cell_name, donor, region_name, tech, type_idx]
        type_name = taxonomy[type_idx][0]
        if type_name not in type_data.keys(): type_data[type_name] = []
        type_data[type_name].append([cell_name, donor, region_name, tech, type_idx])
    print("The number of cells is " + str(len(cell_meta)))
    print("The number of cell types is " + str(len(type_data)))
    for type_name in type_data.keys():
        print(type_name + "\t" + str(len(type_data[type_name])))
    return cell_meta, type_data


def read_directory():
    directory = {}
    directory_name = "/dcs05/lieber/hanlab/jzhou1/Bert_reQTL"
    fold_names = os.listdir(directory_name+"/datasets/snmC-seq3_CG")
    for idx,fold_name in enumerate(fold_names):
        print(str(idx) + "\t" + fold_name)
        cell_names = os.listdir(directory_name+"/datasets/snmC-seq3_CG/"+fold_name+"/"+input_chrom)
        for cell_name in cell_names:
            cell_name = cell_name.split(".")[0]
            lines = cell_name.split("_")
            short_name = "_".join(lines[1:])
            directory[short_name] = [cell_name, fold_name]
    print("The number of cells is " + str(len(directory)))
    return directory


def read_CT_reads():
    directory_name = "/dcs05/lieber/hanlab/jzhou1/LONG_READS"
    directory = read_directory()
    cell_meta, type_data = read_cell_meta()
    methylation_data, feature_data = [], {}
    type_names = sorted(type_data.keys())
    for cell_idx,item in enumerate(type_data[target_type]):
        cell_name = item[0]
        if cell_name not in directory.keys(): continue
        print(str(cell_idx) + "\t" + cell_name)
        cell_name, fold_name = directory[cell_name][0], directory[cell_name][1]
        if os.path.exists(directory_name+"/datasets/snmC-seq3_CT/"+fold_name+"/"+input_chrom+"/"+cell_name+".tsv") == False: continue
        infile = open(directory_name+"/datasets/snmC-seq3_CT/"+fold_name+"/"+input_chrom+"/"+cell_name+".tsv", "r")
        line = infile.readline()
        for line in infile:
            line = line.strip("\n").split("\t")
            chrom,pos,strand,mc_class,mc_reads,total_reads = line[0],int(line[1]),line[2],line[3],int(line[4]),int(line[5])
            key = chrom+"_" + str(pos)
            if key not in feature_data.keys(): feature_data[key] = [chrom, pos, strand, mc_class, mc_reads, total_reads]
            else:
                feature_data[key][4] = feature_data[key][4] + mc_reads
                feature_data[key][5] = feature_data[key][5] + total_reads
    os.system("mkdir ./datasets/snmQTL/snmC-seq3_CT/Minor_types/" + target_type)
    output = open("./datasets/snmQTL/snmC-seq3_CT/Minor_types/"+ target_type + "/" + input_chrom + ".txt", "w")
    for cpg_key in sorted(list(feature_data.keys())):
        item_data = feature_data[cpg_key]
        mc_reads, total_reads = int(item_data[4]), int(item_data[5])
        target = round(mc_reads / total_reads, 5)
        chrom, pos, strand, mc_class = item_data[0], item_data[1], item_data[2], item_data[3]
        output.write(chrom+"\t"+str(pos)+"\t"+strand+"\t"+mc_class+"\t"+str(mc_reads)+"\t"+str(total_reads)+"\t1\n")
        item = {"chrom":chrom,"pos":pos,"strand":strand,"mc_class":mc_class,"total_reads":total_reads,"mc_reads":mc_reads,"target":target}
        methylation_data.append(item)
    print("The number of samples is " + str(len(methylation_data)))
    json.dump(methylation_data, open("./datasets/snmQTL/snmC-seq3_CT/Minor_types/"+target_type+"/"+input_chrom+".json","w"))


def merge_CT_reads():
    taxonomy, cell_types, sub_types = read_taxonomy()
    methylation_data, feature_data = [], {}
    for sub_type in cell_types[target_type]:
        print(target_type + "\t" + sub_type + "\t" + str(len(feature_data)))
        type_data = json.load(open("./datasets/snmQTL/snmC-seq3_CT/"+target_donor+"/"+sub_type+"/"+input_chrom+".json","r"))
        for item_data in type_data:
            position,mc_reads,total_reads,target = item_data["pos"],item_data["mc_reads"],item_data["total_reads"],item_data["target"]
            key = input_chrom + "_" + str(position)
            if key not in feature_data.keys(): feature_data[key] = np.zeros(2)
            feature_data[key][0] += mc_reads
            feature_data[key][1] += total_reads
    for key in feature_data.keys():
        chrom, position = key.split("_")[0], int(key.split("_")[1])
        mc_reads, total_reads = feature_data[key][0], feature_data[key][1]
        if total_reads == 0: target = -1
        else: target = mc_reads / total_reads
        target = round(target, 5)
        item_data = {"donor":target_donor,"type_name":target_type,"chrom":chrom,"pos":position,"mc_reads":mc_reads,"total_reads":total_reads,"target": target}
        methylation_data.append(item_data)
    print("The number of CpGs is " + str(len(methylation_data)))
    os.system("mkdir ./datasets/snmQTL/snmC-seq3_CT/Major_types/"+target_donor+"/"+target_type)
    json.dump(methylation_data, open("./datasets/snmQTL/snmC-seq3_CT/Major_types/"+target_donor+"/"+target_type+"/"+input_chrom+".json","w"))


def merge_type_reads():
    taxonomy, cell_types, sub_types = read_taxonomy()
    type_names = sorted(cell_types[target_type])
    methylation_data, feature_data, coverages, = [], {}, {}
    number_data = np.zeros(len(type_names), dtype=np.int)
    for type_idx,type_name in enumerate(type_names):
        coverages[type_name] = []
        if os.path.exists("./datasets/snmQTL/snmC-seq3_CT/Minor_types/"+type_name+"/"+input_chrom+".txt")==False: continue
        type_data = open("./datasets/snmQTL/snmC-seq3_CT/Minor_types/"+type_name+"/"+input_chrom+".txt","r")
        for line in type_data:
            item = line.strip("\n").split()
            position, strand, mc_class, mc_reads, total_reads = int(item[1]), item[2], item[3], int(item[4]), int(item[5])
            if mc_class != "CTG": continue
            key = input_chrom + "_" + str(position) + "_" + strand
            if key not in feature_data.keys(): feature_data[key] = np.zeros((len(type_names), 2))
            feature_data[key][type_idx][0] += mc_reads
            feature_data[key][type_idx][1] += total_reads
            coverages[type_name].append(total_reads)
        print(str(type_idx) + "\t" + type_name + "\t" + str(np.mean(coverages[type_name])) + "\t" + str(len(feature_data)))
    threshold = np.zeros(len(type_names))
    for type_idx, type_name in enumerate(type_names):
        threshold[type_idx] = max(10, min(30,int(np.mean(coverages[type_name]))))
    for key in feature_data.keys():
        if len(methylation_data)%10000 == 0: print(len(methylation_data))
        chrom, position, strand = key.split("_")[0], int(key.split("_")[1]), key.split("_")[2]
        mc_reads, total_reads = feature_data[key][:,0], feature_data[key][:,1]
        target = np.divide(mc_reads, total_reads, out=np.zeros_like(mc_reads), where=total_reads!=0)
        target = np.round(target, decimals=4)
        target[total_reads < threshold] = -1
        if np.sum(target >= 0) < 1: continue
        number_data = number_data + (target >= 0)
        item_data = {"type_name":target_type, "chrom":chrom, "pos":position, "strand":strand, "target": target.tolist()}
        methylation_data.append(item_data)
    for type_idx,type_name in enumerate(type_names):
        print(str(type_idx) + "\t" + type_name + "\t" + str(number_data[type_idx]))
    print("The number of CpGs is " + str(len(methylation_data)))
    os.system("mkdir ./datasets/snmQTL/snmC-seq3_CTG/Cell_type/"+target_type)
    json.dump(methylation_data, open("./datasets/snmQTL/snmC-seq3_CTG/Cell_type/"+target_type+"/"+input_chrom+".json","w"))


def label_sequence(sequence, MAX_SEQ_LEN):
    nucleotide_ind = {"N":0, "A":1, "T":2, "C":3, "G":4}
    X = np.zeros(MAX_SEQ_LEN)
    for i, ch in enumerate(sequence):
        X[i] = nucleotide_ind[ch]
    return X


def read_GENOME():
    nucleotide_ind = {"N":0, "A":1, "T":2, "C":3, "G":4}
    genome, size = {}, {}
    chromo, current_chr = list(), ""
    DNA_file = open("./datasets/hg38.fa")
    for line in DNA_file:
        line = line.strip("\t\r\n")
        if ">" in line:
            print(line)
            if current_chr == "":
                line = line.split()
                current_chr = "chr"+line[0][1:]
            else:
                genome[current_chr],size[current_chr] = chromo,len(chromo)
                print("the length of %s is %d " % (current_chr,size[current_chr]))
                chromo,line = list(),line.split()
                current_chr = "chr"+line[0][1:]
        else:
            sequence = label_sequence(line,len(line))
            sequence = list(sequence)
            chromo.extend(sequence)
    for chrom in genome.keys():
        np.save("./datasets/hg38_genome/"+chrom, genome[chrom], allow_pickle=True) 
    return genome


def create_jobs():
    cell_meta, region_data = read_cell_meta()
    chroms = ["chr"+str(idx) for idx in range(1,23)]
    taxonomy, cell_types, sub_types = read_taxonomy()
    output = open("extract_data.txt","w")
    for type_name in list(cell_types.keys()):
        for chrom in chroms:
            if os.path.exists("./datasets/snmQTL/snmC-seq3_CAT/Cell_type/"+type_name+"/"+chrom+".json")==True: continue
            command = "python run_CA_methyl.py " + type_name + " " + chrom+"\n"
            output.write(command)
    output.close()


if __name__ == "__main__":
    #create_jobs()
    #read_GENOME()
    #read_cell_meta()
    #read_CT_reads()
    merge_CT_reads()
    #merge_type_reads()
